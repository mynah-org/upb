# Pocket Duplex audit for UPB — progress tracking / EOS / alignment (read-only)

Date: 2026-12-24. Duplex HEAD audited: `cbafaed`. UPB baseline already
covering Duplex: `FINDINGS.md` Pocket Duplex sections through W300–W302
(HEAD `4352a8f`, commit `ef533ff1`) plus
`reviews/20261223_mac_research/DUPLEX_CROSSPROJECT.md` and
`DUPLEX_ROUND2.md`. This report therefore gives **deltas and
confirmations only**, then the topic inventory UPB asked for.
Nothing in pocket-duplex was modified or executed.

UPB needs: (a) STIT `verify()` completeness sensitive to internal
omission / insertion-repeat / appended content (current `p_complete`
blind to internal omission FC 0.90+ and appended 0.91+); (b) internal
phonetic-progress tracking; (c) boundary/word-timing prediction —
on Pocket-TTS causal stream, Mimi 12.5 fps lat32, teacher-forced and
free-running.

## 0. Deltas since UPB's last Duplex transfer (only new material)

Diff `4352a8f..cbafaed` is 7 files (STATE, UPB_TRANSFER, design doc,
Neon review, W300–302 addenda, W300 script, W301 artifact). Three
substantive deltas; the rest is bookkeeping:

1. **W303 tap-rate audit closed (confirmation + sharpening, MEASURED).**
   NeuDecide documented 12.5 Hz is an intermediate stage: graph shape
   arithmetic gives final `audio_embeds` at 3.125 fps (100/2/2/8),
   empirical 4/7/13 frames for 1/2/4 s; `conv1d_1` (512ch) is the
   ~12.5 Hz tap rate-matched to Mimi lat32; final embeds are
   semantic-rate, too coarse for phonetic probes
   ([results-wave300-302-maclocal.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave300-302-maclocal.md:51)).
   Tap causality still unmeasured (padding audit pending) — do not
   cite NeuDecide taps as causal features. UPB FINDINGS had the
   3.125 Hz final / 12.5 Hz intermediate point from W234/W246; this
   closes it with graph-shape proof. No UPB action beyond citation hygiene.

2. **W303 Neon adjudication: 12.5 Hz CTC feasibility is a real ceiling
   for Italian (MEASURED count, Neon review).** On FLEURS-IT train,
   6.9% of utterances are CTC-infeasible at 12.5 Hz (`T < L+repeats`,
   BPE level; median T/L 2.03, p5 0.92), exceeding the pre-stated 5%
   gate
   ([multilingual_multiteacher_design.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/multilingual_multiteacher_design.md:54),
   [neon-review-w303-multiteacher.txt](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/neon-review-w303-multiteacher.txt:9)).
   Design amended: gold-CTC Arm-1 ceiling gate first, no oracle LID,
   channel-matched controls. Transfer: any UPB phoneme/BPE CTC head at
   Mimi 12.5 fps must publish its feasibility rate per language before
   training (Italian/geminate-rich worst case); cf. Duplex W163:
   0% infeasible @12.5 Hz EN-BPE but 6.57% @6.25 Hz, median slack
   +5 frames, ~1.4 frames/token
   ([results-wave163-ctc-accounting.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave163-ctc-accounting.md:10)).
   Non-transferable part: EN-BPE 0% does not clear IT phoneme targets.

3. **W304: offline ≡ streaming Mimi latents (MEASURED, n=1, scoped).**
   Same LS item (39 frames): bundle offline lat32 vs causal chunked
   streaming encode, offset-0 cosine 1.0000, RMSE 0.0002; offsets 1–3
   degrade (0.63/0.26/0.17)
   ([results-wave300-302-maclocal.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave300-302-maclocal.md:65)).
   Consequence: W301 prefix garbage is a training-regime effect
   (adapter trained on full-utterance latents; CTC prefix behaviour
   untrained), not encoder future-leakage. For UPB: Mimi streaming
   parity can be assumed frame-causal w.r.t. chunking (on this item);
   free-running degradation must be attacked via prefix-mode training,
   not encoder fixes. n=1 — do not generalise beyond the gate.

No other new result postdates UPB's FINDINGS W300–W302 section.
W300/W301/W302 themselves are already transferred; confirmations noted
in §2/§5 below.

## 1. Completeness verification — the core Duplex line for UPB (a)

Claim tested across W236–W242 (Neon W236 design, then 4 executions):
**can an external, target-blind verifier on generated latents tell
COMPLETE from truncated/wrong/swapped planned content?** Evidence
class throughout: MEASURED (parent-verified receipts, pre-registered
kill bar ≥.85 AUROC on TRUNC + SWAP). Scope: Pocket-TTS generations
(lat_q and re-encoded domains), causal GRU128 CTC verifiers.

- **Zero-shot real-trained verifier verifies content, misses missing
  tails (W237, MEASURED negative for completion).** V47 lat_q:
  TRUNC1 .524 / TRUNC2 .702 / WRONG .973 / SWAP .865; reenc ≈ lat_q
  (ΔPER ≤.03 — gap is articulation, not latent space). Kill bar fails:
  "Zero-shot real-trained verifier is NOT a usable completion auditor"
  ([results-wave237-completion-verifier.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave237-completion-verifier.md:30)).
  Whole-plan CTC logprob/len is dominated by COMPLETE-pool variance;
  a −1-word truncation sits inside that noise. This is the direct
  Duplex analogue of UPB's `p_complete` blindness: both score
  "does the stream look like the plan overall" and both miss small
  tail/internal deletions. Internal omission specifically was **not**
  manipulated in Duplex (only tail truncation TRUNC1/2, WRONG-plan
  substitution, SWAP, RATE_SLOW 1.35× frame-repeat) — Duplex gives no
  measured internal-omission number; UPB's FC 0.90+ finding stands
  uncontradicted and uncorroborated by Duplex.
- **Self-gen fine-tuning fails (W238, MEASURED negative).** GEN47 PER
  on held-out gens .916 vs zero-shot .758; TRUNC1 .544; WRONG collapses
  (.661 broad). 163 gens far below CTC-from-scratch scale and/or
  espeak-prompt poisoning (causes not separated — recorded design gap).
  Do not propose "fine-tune the verifier on its own generations" at
  small scale.
- **Stronger features do not rescue zero-shot scoring (W241,
  MEASURED negative).** Moonshine-emits verifier (real PER .362 vs
  lat32 .396): TRUNC1 .522 (chance, again) / TRUNC2 .763 / WRONG .974 /
  SWAP .908. "Representation upgrade does NOT rescue zero-shot
  completion scoring" ([results-wave241-emits-auditor.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave241-emits-auditor.md:1)).
  Transfer: swapping UPB's scorer features to a stronger encoder
  without changing the scoring form (whole-plan probability) is
  predicted null for −1-unit omissions.
- **Supervised coverage features partially recover (W242, MEASURED,
  best form tested, still below bar).** 6 plan-conditioned features
  (CTC logprob/len, Viterbi coverage fraction, end score/len, greedy
  PER, duration/plan ratio, final-frame confidence) → MLP:
  TRUNC1 .738 (vs .503 zero-shot) / TRUNC2 .936 / WRONG 1.000 /
  SWAP .800 (degraded)
  ([results-wave242-supervised-auditor.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave242-supervised-auditor.md:16)).
  Reading: coverage/end-state features carry signal whole-plan
  probability dilutes — the one constructive direction for UPB (a) —
  but TRUNC1 .738 at n=49 test items, single split, stream-cut
  negatives (deployment truncations by FlowLM stopping differ) is not
  production grade. Duplex closed the line on lat32
  ("completion knowledge must be internal/supervised, not an external
  zero-shot scorer", FINDINGS summary).

Transferability to UPB (a): **high for the negative lesson, partial
for the fix.** Duplex manipulated tail truncation, not internal
deletion/insertion/append. Appended content (UPB FC 0.91+) has no
Duplex counterpart either — Duplex's WRONG/SWAP are whole-plan
substitutions, detected easily (.86–1.0) precisely because they differ
everywhere. UPB must not cite Duplex WRONG/SWAP ease as evidence about
append/insert sensitivity. What does transfer: (i) any
whole-trajectory likelihood scorer will be weak on −1-unit deletions;
(ii) coverage-fraction + end-state features are the candidate
features; (iii) a supervised auditor needs manipulated negatives
*matching the deployment failure modes* (internal omission, repeat,
append) — Duplex negatives were all tail/whole-plan, so its .738 is a
lower bound on form, not a calibrated UPB expectation. Non-transferable:
Duplex verifier input is generated lat_q; UPB STIT scores teacher-forced
and free-running TTS streams — Duplex W237 shows lat_q≈reenc, so the
latent-domain choice is not the blocker either way.

Invariant from W236 design (still governing): verifier as **auditor,
not EOS-blocker** — no event feedback implies post-EOS babble risk;
emergency interrupt must never be gated on the verifier. Adopt verbatim
for STIT scorer placement.

## 2. Internal phonetic-progress tracking — UPB (b)

Three Duplex results, in increasing strength, all on generative state z
(Pocket FlowLM top state, per-frame available in `Gen.step`):

- **W214b masked reanalysis (MEASURED-scoped, corrected headline).**
  12 EN single-voice utts, scoring masked to inside active speech:
  word-end ≤2f within-utt AUROC z .687 vs eos .592 / elapsed .484;
  remaining-phones R² clock **.719 > z .526** — the original W214
  headline (.896 / .788) was dead-tail driven and is superseded
  ([results-wave214b-masked-reanalysis.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave214b-masked-reanalysis.md:1)).
  Lesson for UPB probes: always mask dead tails and report
  within-utterance AUROC; pooled-unmasked progress numbers inflate.
- **W247 internal completion at scale (MEASURED-scoped, positive).**
  48 gens (12 texts × 4 seeds, 1 voice), LOTO + within-utt: word2
  zPCA32 .880 within-utt vs elapsed .819 / eos .771; remaining-phones
  R² LOTO z .786 vs clock .251
  ([results-wave247-internal-completion.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave247-internal-completion.md:23)).
  Reconciliation with W214b: rate variance across seeds weakens the
  clock and lets z's plan-pointer dominate; under uniform rate the
  clock wins. Both stand at their protocols; **rate variance is the
  discriminating variable**. Deployment shape: advisory-only
  (suspension-point selection), never gating barge.
- **W295 production protocol LOUO (MEASURED-scoped, confirmation).**
  zPCA32+eos ridge+Platt: .894 vs clock .838 on held-out texts;
  shipped in-sample .913 — honest gap +.056, in-sample optimism +.019
  ([results-wave295-z-louo.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave295-z-louo.md:1)).
  Already in UPB FINDINGS (W295 line); confirmed unchanged.

Transferability to UPB (b): **direct but conditional.** UPB's §71b
warp/truncation battery showed EOS = content-plan completion × acoustic
end (RATE_SLOW fires at warped completion; TRUNC_ONLY suppresses
~−10 logits). Duplex W247/W295 independently show generative z carries
plan-progress beyond clock *when rate varies* — convergent evidence
that a content-pointer exists in this backbone family. Conditions UPB
must carry: 1 voice, EN, ≤48 utts, linear probes only, teacher
phoneme-ctc-en alignment labels (silver-label ceiling applies). A UPB
progress head needs the same LOTO + within-utt + rate-variance-varying
protocol before any claim; expect clock to win under uniform-rate
teacher forcing. Free-running vs teacher-forced: Duplex probes are on
free-running generations (realised content); no teacher-forced progress
number exists in Duplex — UPB TF progress claims cannot cite Duplex.

**W300 extension (already transferred, confirmation):** z predicts
*realised* word boundaries in generated speech AUROC .750 vs clock .276
(16 utts), but realised WER 1.073 confines it to realised-not-intended
content
([results-wave300-302-maclocal.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave300-302-maclocal.md:12)).
For UPB (b) this cuts both ways: internal state tracks what was
actually said — exactly what a completeness scorer needs — but only
if generation quality is high enough that realised≈intended is
checkable; at WER 1.07 intent-gap detection is impossible.

## 3. Boundary / word-timing prediction — UPB (c)

- **Causal acoustic boundary probes work (W100/W103, MEASURED).**
  Next-phone-boundary ≤2 ticks: GRU probe AUROC .983, MAE 0.47 ticks
  vs duration prior .764/1.40 (majority 1.25) — but base rate .830
  inflates AUROC; MAE is the meaningful metric
  ([results-wave100-boundary-pred.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave100-boundary-pred.md:1)).
  Word-completion ≤4 ticks AUROC .870, MAE 2.34 vs prior 3.97 (W103,
  via DUPLEX_CROSSPROJECT §2; receipt not re-read this pass — see
  NOT-verified). Scope: recogniser-side causal state on real pool
  speech (37d DSP+lat32 @12.5 Hz), not generative state.
- **Generative-state boundary readout = eos logit (W190, MEASURED
  negative for probes).** Enlarged pause set (152 positives): zPCA32
  LOUO .854 ≈ scalar .856 ≈ eos-probe .851; raw eos pooled .901 best.
  "Probe-form boundary readout closed; the eos logit is the readout"
  (STATE W190 entry). W182's thin-n z-edge superseded. Do not build a
  separate z-probe for pause boundaries; for word-boundaries inside
  speech use W214b/W247 form (within-utt, masked).
- **Offline-feature boundary gains are right-context artifacts
  (W110→W116/W122, FALSIFIED for streaming).** Moonshine-embedding
  boundary AUROC .927 full-context collapses causal (MAE .77 vs
  latents .55). Any UPB boundary head on offline embeddings must pass
  a prefix-truncation causality audit (K-surrender, W146: emits PER
  .717@−160 ms, .927@−320 ms).
- **Rate/feasibility ceiling (new, §0.2):** word-timing heads at
  12.5 fps face the Italian feasibility ceiling for phoneme targets;
  phone-boundary MAE 0.47 ticks is EN-pool scope.

Transferability to UPB (c): recogniser-side boundary prediction
(MAE-form, base-rate-corrected) transfers as method; generative-side
word-timing transfers only via W214b/W247/W300 protocols above.
Non-transferable: Duplex boundary consumers are duplex actuation
(graceful yield at next phone boundary, W72) — UPB has no yield; the
head itself is reusable, the policy is not.

## 4. CTC / alignment / monotonic progression; GRU heads

- **FALSIFIED — monotone multi-horizon hazard as progression tracker
  (W181 + W184, MEASURED negatives).** VAP-style independent and
  monotone cumulative-hazard heads on RES10 lose to the single cont12
  head at every horizon (@+320 ms: ref .746 vs MH-ind .625 / MH-mon
  .621)
  ([results-wave181-multihorizon.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave181-multihorizon.md:1));
  cont12-anchored multi-task variant also loses (H320 .590 vs ref .746;
  anchor head itself degrades .722)
  ([results-wave184-anchored-mh.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave184-anchored-mh.md:1)).
  Mechanism: all-tick short-horizon labels dilute burst-end dynamics.
  Reopening condition stated: ~10× panel data (still 3 AMI meetings —
  unmet). **Do not re-propose monotone/multi-horizon heads for UPB
  progress tracking without new data at that scale; cite this
  falsification.** DUPLEX_ROUND2 §2 confirms untouched post-W219.
- **Implicit monotonicity only in shipped code:** CTC collapse and
  RNNT joints are monotonic by construction; W218 argmax change-points
  serve as boundary events. No monotonic remaining-content regressor
  deployed anywhere in `stack/`. The "played-cursor" offered in
  Duplex UPB_TRANSFER was never implemented as a tracker.
- **Feasibility/counting discipline (MEASURED method):** explicit
  `T ≥ L+repeats` counts, `zero_infinity=False` with dropped counts
  reported (W163 §0.2; W210: 0/7407 infeasible EN-BPE @12.5 Hz).
  Char-CTC @12.5 Hz is 55.5% infeasible and fails completely (W96/W114a
  via CROSSPROJECT §3) — target granularity must match frame rate.
- **Lightweight GRU temporal heads (MEASURED-mature):** stepped
  GRUCell equivalents bit-match batch forward (≤3e-5 logit diff,
  W126); per-tick ~0.08–0.09 ms vs Mimi encode ~7–8 ms — tick budget
  is encode-bound. Capacity: hazard head hid64≈hid128, hid32
  underpowered (W194); BPE student hid384 saturates (W210).
  Transfer: a UPB progress/boundary GRU head is compute-free relative
  to Mimi encode; capacity beyond hid128 buys nothing at panel scale.
- **Alignment label trust:** XLSR/phoneme-CTC teacher spans for phone
  labels (fails=0 after W209 rebuild); silver-vs-gold boundary
  disagreement ~0.34 s median caps any silver-label progress claim
  (CROSSPROJECT §3). Pseudo-gold frame labels (W102): teacher-heard
  pronunciation → Viterbi alignment trains recognisers at +.093 PER
  cost, zero downstream WER cost — the only Duplex mechanism whose
  labels describe pronounced content (see §6).

## 5. EOS / completion / silence semantics — transfer boundary

Four mechanisms must not be conflated (CROSSPROJECT §7, confirmed
unchanged; no post-W302 delta):

- **Generation EOS (Duplex):** backbone eos logit crosses −1.0 →
  1-frame countdown stops. Free-running threshold tuning: W180
  θ=−4.5/k=1 passed on its phrase set (100% calm+conversational),
  **falsified as universal in W186** (held-out: conversational .67 <
  .80 bar; polysyllabic drawl 32–40f), corrected to **eos∨cap25
  hybrid** (W189: 12/12)
  ([results-wave189-eos-cap-hybrid.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave189-eos-cap-hybrid.md:1)).
  Mechanism: eos operating range in long gens is [−5.6,−3.5], crossing
  −1 only at short-phrase ends; eos is a linear readout of z.
  **Non-transferable to UPB TTS EOS directly:** Duplex EOS numbers are
  regime-bound (cfg/threshold differ: UPB cfg2/thr−1 guidance-combined
  vs Duplex pocket_gen −1.0 countdown vs Mynah no-CFG/thr−4.0). What
  transfers: threshold tuned on one phrase-length regime does not
  transfer to another; eos∨cap hybrid shape; "energy-calm ≠
  linguistically complete" (W189 scope note — a cap cut at a low-energy
  point may truncate phonetic content).
- **EOT/turn-final (user-side):** sustained-p controller head;
  dialogue-grade AUC ~.68 vs .94 read speech — read-speech finality
  does not transfer to dialogue. Not UPB TTS EOS; cite only for
  silence≠completion discipline.
- **Interruption/barge + YIELD (actuation):** edge-event detectors +
  user-quiet resume gate; tentative-then-confirm shape (duck on onset,
  yield after 480 ms sustained) perfect only on synthetic panel
  (W144), natural AMI saturates ~.73@+800 ms. Duplex-specific; UPB
  imports only the invariant: **never gate emergency interrupt on a
  completion verifier** (W236).
- **Silence mechanics:** decoder energy floor ≈ peak−31 dB (0/524
  frames below peak−35 dB, W179) — punctuation makes no gaps; pause
  labels at fixed dB thresholds are degenerate by construction. UPB
  silence features on generated audio need relative-dip labels
  (rel-30) with energy-coupling caveats (W182/W190).
- **Streaming/partials (confirmation, no delta):** holdback-k
  stable prefix k=2 (.981 prec vs final, 200 ms delay, W139
  [results-wave139-stable-prefix.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave139-stable-prefix.md:1))
  remains the revision interface; Moonshine streaming partials churn
  (66% word-prefix of final). W301 confirms prefix-mode recognition
  quality (adapter trained on full-utterance latents) is the open
  problem, plumbing solved (Mimi 6.88 ms + adapter 0.88 ms / 80 ms
  frame; W304 parity §0.3). UPB relevance: any streaming scorer
  consuming prefixes must budget ≥320 ms emit delay (W146) and use
  two-tier tentative/committed consumption.

## 6. Distillation (posterior-KL W231/W239; trajectory W245) — UPB relevance

- **Posterior-KL closed for the tested pairing (W231/W239, MEASURED
  negatives with corrected scope).** W231 intact 50 Hz targets
  (collapsed PER .451 vs pooled .970/.972): α=0.1/T=1 .638 vs gold .644,
  CI [−.018,+.006] covers 0
  ([results-wave231-kd-50hz.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave231-kd-50hz.md:1)).
  W239 sweep α∈{.5,1,2}+staged: −.003/+.009/+.017 (α=2 harmful, CI
  excludes 0)/staged +.011 — all NOT-REAL
  ([results-wave239-kd-strong.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave239-kd-strong.md:1)).
  Scope (honest): single intact point at W231 (α=.1, ~4% of CTC loss);
  pooled-target forms were destroyed targets (blank dominates 80 ms
  bins) — collapsed-PER preflight is the durable method residue.
  Does **not** falsify hidden-state/trajectory KD.
- **Trajectory KD (W245, MEASURED NO-GO at scale).** Causal student
  (logmel conv + GRU256, 1.12M) regressing pooled emits trajectories,
  1,482 items: pure-distill linear PER .528 vs lat32 .502 / emits .356 /
  supervised-only .578 — beats supervised (−.050) but fails ≥40%
  gap-closure gate → NO-GO
  ([results-wave245-distill.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave245-distill.md:1)).
  Later matched-capacity decomposition (W266–268, in FINDINGS):
  KD lift −.049 real, causality −.050, lat32 bottleneck +.085;
  lagged-target and MLP-predictor variants falsified. W233:
  representation > lookahead (lat32+400 ms hurts +.036; bidirectional
  ceiling closes only 31% of .188 emits gap
  [results-wave233-lookahead-repaired.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave233-lookahead-repaired.md:17)).

Transferability: UPB already recorded W245/W231/W239 correctly in
FINDINGS; this audit confirms no revision. For STIT scorer design the
import is negative-methodological: do not distil phoneme posteriors
into a BPE/phoneme scorer head expecting completion sensitivity;
encoder-function/trajectory transfer is the only live (still NO-GO at
1.5k scale) direction, and its Duplex gains are same-speaker/
corpus-scoped (W269/W274: DailyTalk 2-speaker collapse .408→.979
unseen-speaker; W280 multi-corpus mixing helps modestly .950→.911).
Any UPB distillation claim needs speaker-disjoint + unseen-corpus
revalidation before tuning conclusions.

## 7. Demonstrated / promising / falsified — explicit separation

**Demonstrated (MEASURED, scoped as stated):**
- Zero-shot whole-plan CTC scoring cannot detect −1-word truncation
  in any tested representation (lat32/emits/broad/self-gen): TRUNC1
  ≈ chance (.52–.55) — W237/W238/W241.
- Supervised coverage/end-state features recover TRUNC2 (.936) and
  partially TRUNC1 (.738) — W242 (n=49, below production bar).
- Generative z carries word-completion beyond clock under rate
  variance (W247 LOTO .908/within .880; W295 LOUO .894 vs .838);
  clock wins under uniform rate (W214b rem R² .719 vs .526).
- Causal GRU boundary prediction MAE 0.47 ticks (W100, base-rate caveat).
- Monotone/multi-horizon heads lose at panel scale (W181/W184).
- Posterior-KL into BPE student null/harmful (W231/W239); pooled
  posterior targets destroyed (collapsed PER .97 both schemes).
- eos∨cap25 hybrid passes held-out pacing (W189); eos-only threshold
  fails held-out (W186).
- Holdback-k=2 stable prefix operating point (W139).
- 12.5 Hz IT feasibility 6.9% infeasible (W303 count); Mimi
  offline≡streaming latents n=1 (W304).

**Promising hypothesis (untested or thin — do not cite as result):**
- Supervised auditor on emits features with deployment-matched
  negatives (internal omission/repeat/append) — Duplex queued,
  low priority, unimplemented (W241/W242 close).
- cont12-anchored multi-task at ~10× data — reopening condition
  unmet (W184).
- NeuTTS-Mini planned-unit EOS masking (mask EOS until planned units
  emit END; GAP/DUR events) — external inventory only, planned-side,
  explicitly not played-content verification (W221/T221-2).
- z-advisory for graceful suspension-point selection — advisory-only
  candidate, no actuation validation vs eos-stop splice (W247/W260).
- Prefix-mode training to fix W301 streaming recognition — direction
  identified (W304), no trained result.

**Already falsified (do not re-propose without new evidence/data):**
- External zero-shot completion scorer on generated latents (W237–241).
- Self-gen verifier fine-tuning at ~163-item scale (W238).
- Monotone cumulative-hazard / all-tick multi-horizon progression
  heads at 258-episode scale (W181/W184).
- Pooled-target posterior-KL (mean/max) — target destruction (W229);
  intact-target posterior-KL at α≤2 for this pairing (W239).
- Universal eos threshold (W186); probe-form pause-boundary readout
  beyond eos logit (W190); remaining-phones z>clock under uniform
  rate (W214b reversal); lagged trajectory targets; MLP trajectory
  predictor (W266–270 via FINDINGS).

## 8. Ranked transferable ideas for UPB STIT scorer / progress tracking

1. **Supervised coverage auditor with deployment-matched manipulations
   (highest value for UPB (a)).** Replace/augment whole-plan
   `p_complete` with Viterbi coverage fraction + end-state features,
   trained on manipulated negatives that include *internal omission,
   insertion/repeat, and appended content* (Duplex manipulated only
   tail/whole-plan, so UPB must generate its own negative taxonomy;
   Duplex W242 shows the feature form carries signal: TRUNC1
   .503→.738). Pre-register per-class recall + twin false-alarm;
   keep auditor advisory, never EOS-gating (W236 invariant).
   Evidence: [results-wave242-supervised-auditor.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave242-supervised-auditor.md:16),
   [results-wave237-completion-verifier.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave237-completion-verifier.md:30).
2. **Internal-z progress probe under rate-variance protocol (UPB (b)/(c)).**
   Linear zPCA32+eos probe with LOTO + within-utterance masked scoring,
   evaluated across speaking-rate variance (warp battery); report
   clock baseline alongside and expect clock=z under uniform rate.
   Use for realised-content word-boundary timing (W300) and advisory
   completion evidence; mask dead tails (W214b lesson) or numbers
   inflate ~2×. Evidence:
   [results-wave247-internal-completion.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave247-internal-completion.md:23),
   [results-wave214b-masked-reanalysis.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave214b-masked-reanalysis.md:1),
   [results-wave295-z-louo.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave295-z-louo.md:1).
3. **Evaluation-defect gates before any scorer claim (method transfer).**
   Collapsed-PER preflight for pooled posteriors (W229/W231);
   CTC feasibility accounting per language at 12.5 fps (W163 + W303
   IT 6.9%); future-perturbation causality audit with exact
   receptive-field accounting; zero-audio/metadata lookup control;
   frame-0 label-edge exclusion (W225→W230). Evidence:
   [results-wave231-kd-50hz.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave231-kd-50hz.md:1),
   [multilingual_multiteacher_design.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/multilingual_multiteacher_design.md:54),
   [results-wave163-ctc-accounting.md](/Users/gabrielemastrapasqua/source/personal/pocket-duplex/experiments/results-wave163-ctc-accounting.md:10).
   (Runner-up, folded into #2 protocol: MAE-form boundary reporting
   with base-rate correction, W100.)

## NOT verified

- No Duplex script, job or test was executed; every number is a
  citation from a committed receipt/living doc, not a reproduction.
  Raw JSONL/pickle caches (`/tmp/w23*`, `/tmp/w24*`, emits extracts)
  were not inspected.
- W103 word-boundary receipt, W236 design doc body, W260 stack
  receipt, and `stack/` source were taken via CROSSPROJECT/FINDINGS
  summaries, not re-read in full this pass; W300 script body
  (`w300_perception_generation.py`, added in `cbafaed`) not audited.
- W304 parity is n=1 item as receipted; generality unverified.
- W303 6.9% feasibility count: taken from design doc + Neon review
  text; underlying counting script/output not located or re-run.
- Internal-omission / insertion / append manipulations: **absent**
  from Duplex receipts searched (`results-wave*.md` 237–242, 247,
  300–302); absence claim is scoped to those files + STATE/FINDINGS
  greps, not a whole-repo proof.
- UPB-side `p_complete` battery numbers taken as given in the task;
  STIT code not re-audited here.

