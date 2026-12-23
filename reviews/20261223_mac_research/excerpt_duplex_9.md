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

