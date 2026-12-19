# Independent research report: UPB, cross-project transfer, and a lightweight phonetic S2S

**Date:** 2026-12-17. **Author role:** independent senior ML research scientist (read-only investigation).
**Scope:** UPB checkout at `0f3c2510` and local `mynah-s2s` at `/Users/gabrielemastrapasqua/source/personal/mynah-s2s`.
**Constraints honoured:** no code, plan, queue or checkpoint modified; no GPU experiment launched; no other model consulted.
This file is the sole deliverable. Evidence classes follow [AGENTS.md](/Users/gabrielemastrapasqua/source/personal/upb/AGENTS.md):
MEASURED, NEGATIVE (tested form only), INCONCLUSIVE, HYPOTHESIS. Speculation is labelled DESIGN or SPECULATIVE.

## Executive summary

**UPB has measured supervised acquisition, not yet universal composition.** A Pocket FlowLM backbone conditioned by a
0.86M articulatory-feature encoder acquires *seen* sounds cheaply (French in 500 steps, German `ç` by 500 steps,
Kabyle emphatics marked) and marks a *held-out spreading modifier* (`zˤ`) above flat controls. It has not shown
complete held-out phoneme realisation with base identity preserved across seeds, core-lane composition (held-out `q`
is realised as `k`), retention through a second acquisition, reliable stopping after continuation, or cross-voice
access. No checkpoint holds two gated acquired capabilities. Details: [FINDINGS.md](/Users/gabrielemastrapasqua/source/personal/upb/FINDINGS.md),
[PLAN.md](/Users/gabrielemastrapasqua/source/personal/upb/PLAN.md) §1–2, §13.0.

**What is missing is not more languages; it is identifiability, alignment, and measurement.** The encoders are
near-additive feature maps, so composition is decided in the backbone, where nothing in the flow-matching loss
prefers a factorised response over one template per phone vector — and templates win on real speech because of
allophony. The training design confounds features with hosts (effective hosts 1.0–1.8; no valid consonant held-out
cell exists in the seven languages), the fixed-norm interface dilutes the base when a modifier grows (modifier
≈1.75× core norm), phones enter as an unaligned prefix at 12.5 Hz so fast contrasts share one or two latent frames,
and prompts leak language and channel. The ideas that target those causes (PLAN §13 I1–I8: feature-group guidance,
factored tokens, frame grounding, prompt decoupling, episodic hold-out, gestural phases + monotonic progress) were
designed in December and, with one partial exception, never run. The last months instead falsified a series of
dose/replay/LR stabilisers — valuable negatives that now point back to interface, objective and data design.

**Mynah-S2S should import UPB's stopping, prompt, frontend-provenance and contrast-evaluation science now**, without
waiting for a UPB release. Both projects drive the same Pocket FlowLM + Mimi + EOS head; UPB's free-running head
refit, CFG/EOS tomography, prompt-target contract, fail-closed G2P receipts and twin false-alarm discipline apply
directly to Mynah's phoneme talker. The reverse transfer matters too: Mynah's single-process continuous batching,
CUDA-graph frame step and cohort scheduling are the serving path UPB lacks.

**A genuinely lightweight duplex S2S is plausible, but not as a faster cascade.** The promising direction is a
*shared 80 ms phonetic clock*: one streaming encoder emitting soft articulatory-feature posteriors (plus a small
prosodic residual) at Mimi's 12.5 Hz, a tiny duplex controller on those features, an interchangeable text LLM on the
slow loop, and a Pocket/UPB talker consuming the same features with explicit monotonic progress. Turn-taking,
backchannels and barge-in are phonetic/prosodic behaviours; representing them in the same feature space as synthesis
should generalise across languages better than today's English-trained GRU on opaque layer-15 features, and should
cut compute by removing the duplicate 8 s window encode and the 31-codebook refinement of heavy duplex models.
Section 4 details three concrete variants (phonetic-bottleneck duplex, single-trunk continuous duplex, two-clock
fast/slow duplex), why each might fail, and CPU/generation-only tests that discriminate before any training.

**Cheapest decisive next steps (all ≤ ~2 GPU-h, most 0 GPU-h):** (1) codec discriminability + additivity audit on real
speech; (2) G-ctl single-feature sweep on existing checkpoints; (3) norm-balanced generation test (does reducing the
modifier share recover the base?); (4) prompt-swap test; (5) union-retrain vs continuation matched comparison design;
(6) Tyger GRU on streaming vs phonetic features (offline, existing tracks). Section 5 gives decision rules for each.

## Contents

1. Method and sources read
2. UPB today: architecture, what is measured, what is not
3. Q1 — What is missing toward a universal phonetic backbone
4. Q2 — What Mynah-S2S can reuse from UPB (and vice versa)
5. Q3 — A novel lightweight multilingual full-duplex S2S
6. Prioritised falsifiable experiments
7. Risks, limits, and what was not verified
8. References

## 1. Method and sources read

I read the binding objective first ([PLAN.md](/Users/gabrielemastrapasqua/source/personal/upb/PLAN.md) §0,
[objectives.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/objectives.md)), then live state
([STATE.md](/Users/gabrielemastrapasqua/source/personal/upb/STATE.md), 864 lines incl. nights of 2026-12-16/17),
established results ([FINDINGS.md](/Users/gabrielemastrapasqua/source/personal/upb/FINDINGS.md)),
architecture ([architecture.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/architecture.md),
[encoder.py](/Users/gabrielemastrapasqua/source/personal/upb/upbn/encoder.py),
[schema_v3.py](/Users/gabrielemastrapasqua/source/personal/upb/upbn/schema_v3.py)), trainers and objective
([train.py](/Users/gabrielemastrapasqua/source/personal/upb/upbn/train.py),
[acquire3.py](/Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire3.py),
[objective3.py](/Users/gabrielemastrapasqua/source/personal/upb/upbn/objective3.py)), track rules
([SUPERVISED_TRACK.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/SUPERVISED_TRACK.md),
[NEXT_CYCLE.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/NEXT_CYCLE.md),
[OBJECTIVE_R6.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/OBJECTIVE_R6.md)), playbooks
([EOS_PLAYBOOK.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/EOS_PLAYBOOK.md),
[ACQUISITION_PLAYBOOK.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/ACQUISITION_PLAYBOOK.md)),
the idea inventory ([IDEA_INVENTORY.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/IDEA_INVENTORY.md)),
capability/registry ([MODEL_CAPABILITY.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/MODEL_CAPABILITY.md),
[MODEL_REGISTRY.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/MODEL_REGISTRY.md)), the staged S2S vision
([UPB_S2S_VISION.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/UPB_S2S_VISION.md)) and ecosystem boundaries
([ECOSYSTEM.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/ECOSYSTEM.md)). PLAN §13 (the 13 December night
synthesis, diagnoses D1–D4 and ideas I1–I8) is load-bearing throughout; where §13.5/§13.9 correct §13.1–13.4 I follow
the later text, as §13.0 instructs.

For Mynah-S2S I read the local checkout's [README.md](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/README.md),
[modes.md](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/docs/modes.md),
[architecture.md](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/docs/architecture.md) (VoiceChat V2),
[hybrid-multi.md](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/docs/hybrid-multi.md),
[research-summary.md](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/docs/research-summary.md),
[limitations.md](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/docs/limitations.md),
[benchmarks.md](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/docs/benchmarks.md),
[DESIGN.md](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/hybrid/DESIGN.md) (ears, controller, runtime),
the phoneme-TTS lab ([labs/phoneme_tts/README.md](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/labs/phoneme_tts/README.md)),
and serving code ([own.py](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/hybrid/tts/pocket/own.py) — Pocket runtime;
[frontend.py](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/hybrid/tts/phonemes/frontend.py) — lexicon G2P;
[own.py (ears)](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/hybrid/ears/own.py) — batched Nemotron + GRU).
I did not re-run any readout, open worker artefacts, or inspect weights; worker-side numbers are cited as recorded.

Literature was consulted via web search for Pocket TTS/CALM, Tyger/Nemotron, Moshi/Hibiki, Freeze-Omni,
articulatory composition (Allosaurus/Allophant, SPARC), continual-learning mitigations, and turn-taking science
(VAP). URLs are in §8. Where a web source and the repositories disagree, the repositories win.

## 2. UPB today: architecture, what is measured, what is not

### 2.1 Architecture in one page

UPB replaces Pocket TTS's text conditioning with a phonetic encoder; the acoustic backbone is otherwise Pocket's.

- **Backbone (foundation).** Kyutai Pocket TTS English 24-layer FlowLM (causal transformer, 1024-d, RoPE) over Mimi
  continuous latents: one 32-d vector per 80 ms frame at 12.5 Hz, 24 kHz audio. A small flow head (SimpleMLPAdaLN)
  maps the backbone state `z` to the next latent in one step (LSD — Lagrangian self-distillation; CALM,
  arXiv:2509.06926). A linear EOS head `flow_lm.out_eos` (1,025 parameters) on the guidance-combined state decides
  stopping (served threshold −1). G1 totals 316.0M backbone + 0.86M encoder parameters, ~1.27 GB fp32
  ([MODEL_CAPABILITY.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/MODEL_CAPABILITY.md) §1). The public
  100M Pocket uses 6 layers; UPB and Mynah both use the 24-layer English foundation, so parameter counts differ —
  a point worth stating whenever "100M" is quoted.
- **Encoder** ([encoder.py](/Users/gabrielemastrapasqua/source/personal/upb/upbn/encoder.py), `UPBEncoder`). IPA text →
  segments ([phonetics_v2.py](/Users/gabrielemastrapasqua/source/personal/upb/upbn/phonetics_v2.py)) → per-segment
  vector → `front_norm` → low-rank language FiLM (rank 16, dropout 0.4, null row structurally zero) → two ConvNeXt
  context blocks (kernels 3 and 5, receptive field ±3 segments) → `out_norm` → projection → L2-normalise × gain
  (target norm 32). Output replaces the backbone's text prefix. Four arms share everything except the segment→vector
  front: `atomic_fixed` (embedding row + `<unk>`), `flat_v2` (87-d features → MLP), `hybrid_v3`, `hybrid_v3_shuffled`.
- **Hybrid front.** `core = additive(x without modifier lane)`; `gate = sigmoid(mod_gate(core)) * x[modifier lane]`;
  `h = core + mod_scale * (gate @ modifier)`; plus `inter = inter_out(gelu(inter_in(x)))` (rank 32, zero-initialised
  output, dropped per token at 30% in training without rescaling). Modifier rows start random and train only where a
  modifier occurs. By construction an emphatic sits at plain + shared offset even untrained — architecture, not
  learning ([FINDINGS.md](/Users/gabrielemastrapasqua/source/personal/upb/FINDINGS.md)).
- **Schema v3** ([schema_v3.py](/Users/gabrielemastrapasqua/source/personal/upb/upbn/schema_v3.py)): 129 features in
  lanes `core` (two ordered articulatory events: closure/onset + release/offset, so `p͡f ≠ t͡f`, `a͡ɪ ≠ a`),
  `modifier` (+ stress), `tone` (3-point contour), `state` (known/unknown/inapplicable per suprasegmental group from a
  per-language annotation profile), `unknown`. An emphatic differs from its twin by one bit (`mod_pharyngealized`);
  voicing is privative. A typed-boundary lane (A1) is append-only and off by default.
- **Training.** Parents: [train.py](/Users/gabrielemastrapasqua/source/personal/upb/upbn/train.py) (revision 2,
  corrected dropout/clipping/resume) from the English foundation on seven languages (cs, en, hi, it, sw, xh, yo),
  22.3 h, 11,412 rows, 8,000 steps × batch 8 = 64k draws. Acquisition: [acquire3.py](/Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire3.py)
  (revision 3+) — joint/selective/encoder scope, donor share 0.5 (0.25 in later B3 arms), stratified replay, optional
  twin contrast pass, function-space anchor, history noise. Objective: [objective3.py](/Users/gabrielemastrapasqua/source/personal/upb/upbn/objective3.py)
  fixes the learned loss weight to constant log-variance 0 (the revision-2 scalar drifted and dominated clipping),
  reports `flow_diag`/`flow_distill`/EOS separately, shares every random draw between true and twin texts.
  Checkpoints carry `model` + `ema` + encoder + optimiser + RNGs; evaluation reads RAW or EMA explicitly.

Two tracks judge success apart ([SUPERVISED_TRACK.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/SUPERVISED_TRACK.md) §1):
Track S (plain supervised continuation + replay → promoted generations) must not wait for Track C (held-out
composition, causal interventions). Zero-shot composition is explicitly *not* a promotion prerequisite. That split
is sound and this report keeps it: Q1 asks what Track C still owes, without demoting Track S gains.

### 2.2 What is measured (scope-limited)

- **Seen acquisition works without exotic losses.** Kabyle `q` recall and `zˤ` marked rate rise over matched
  replay-only controls in 1,000-step continuations (q +0.53/+0.57; zˤ +0.42/+0.58; twin false alarms fall). Plain
  supervision (K0/K0b, no twin term) reaches joint `zˤ` 85/72 of 150 at 1k and 108/92 at 2k, twins preserved, `q`
  0.23–0.26 (parent 0.02) — partial, base good, marking short. The twin term is therefore not needed for emphatics;
  it buys marking at twin cost (see §2.3). French (in-hull) is acquired at 500 steps: PER 0.351 (parent) → 0.104/0.105,
  paired Δ −0.247; German `ç` is acquired (0.996/0.991 @500 vs 0.314 zero-shot, later QUOTABLE incl. codec tier).
  Spanish is flat from 100 steps (PER-level only; contrast cells uncalibrated). See STATE Gate-0 and nights 1–3.
- **Held-out modifier *marking* replicates; held-out *phoneme* does not (yet).** With `zˤ` absent from acquisition,
  hybrid recall 0.73/0.71/0.81 (FA 0.04/0.00/0.08) vs flat 0.20/0.09/0.18; paired hybrid−flat on recall−FA
  +0.53/+0.62/+0.59. Joint holdout `{zˤ,sˤ}` replicates on marking over three seeds and on a second hybrid parent.
  Causally, removing the pharyngeal feature/lane/output collapses marking (0.73→0.07–0.09), injecting it on plain `z`
  creates marking (0.49 vs 0.04), response is thresholded at 0.5–0.75× strength. **But** with base identity required
  (marked AND decoded `z`), seed 2 sits at flat level (30 vs 31 of 150); above trained strength the base collapses
  (decoded `z` 0.75→0.20 from strength 1→1.5) while trained hosts survive. FINDINGS is precise: "VALIDATED:
  modifier MARKING … Marking is NOT a realised phoneme." Signal measures (EXPLORATORY) show the effect is not
  snapping to trained `ðˤ` (held-out `zˤ` decoded `z` 110–117/150, posterior on `ð` 0.01–0.07) and moves both the
  consonant centroid (−427…−954 Hz) and the following vowel (−158…−206 Hz, to the real-emphatic value), graded and
  voicing-specific. That is the strongest composition evidence — for a *spreading* feature.
- **Encoders are near-additive; the backbone decides.** Interaction residual 4% of core; left-out phone predicted at
  cosine 0.992 (hybrid) / 0.976 (flat), while one-feature neighbours sit at 0.79/0.73 — features are well separated
  at the input. Identical encoder inputs across seeds yield 2–4× acoustic spread. Seen-language PER ties across arms
  (0.250–0.254). The hybrid advantage, where it exists, is therefore not "better input geometry" in general; it is a
  backbone-response difference to a gated modifier direction. The shuffled arm also acquires seen `q`, so acquisition
  alone proves nothing about structure — and its map is defective for emphatics (NDR-01: 28/67 Kabyle types kept true
  vectors), so hybrid−shuffled has no single-factor reading.
- **Dose hurts past an optimum; stabilisers tested so far do not fix it.** French 4k−500 = +0.056/+0.072 PER (both
  seeds, CIs >0); retention @4k fails (+0.021…+0.034 vs +0.015 bound); RAW ≈ EMA ≤2k, RAW worse at 4k → overexposure
  in weights, EMA lag secondary. Replay composition (B1 BAL-50/50), cosine LR decay (B2-B), donor-share titration
  (B3), scalar backbone-LR (LRBB03), isotropic blend (BB-INTERP), layer-subset grafts (I2) are each NEGATIVE for the
  tested form/dose. Kabyle consolidates unlike French (q 0.576 @2k → 0.848/0.727 @4k) — cost depends on hull distance.
  Dose is language×content specific: FR R1 (1 h) caps 4/3 vs R3 (3 h) 10/13; DE R2 (2 h) caps 1/1 like R1; nasal-final
  load is a partial cause (FRNAS caps 7/7; PT 12/11); fragment donors prevent caps but cost PER (+0.04 full, +0.01–0.02
  seconds-matched) — a tradeoff curve, no free win.
- **Stopping regresses after every tested continuation; locus is the backbone.** Caps are mostly silent tails
  (63/66 SILENT TAIL, 0 BABBLE in M2b). CFG is load-bearing: FX3-500 at cfg 1.0 gives PER 0.168 with 54/100 caps vs
  cfg 2.0 PER 0.104 with 1 cap, and the penalty is intrinsic (completed-both deletions 198 vs 102), not tail
  insertions. Head and encoder grafts are inert; backbone grafts double-dissociate (BB1 rescue 10→1, BB2 transfer
  2→12). Cap items *stretch* in time (125 vs 84 frames, same normalised cursor/final mass) — stretch, not stall.
  Threshold shift −2/−3 rescues caps at zero PER cost diagnostically; parent-anchored EOS-logit matching (λ=0.03)
  rescues seed 11 (1 vs 10 caps) but fails seed 23 (13 caps) and fails retention @4k. No serving change is authorised.
- **Sequential acquisition interferes; preservation screens all fail.** W2→DE→ES erodes DE by Δ+0.037 (past the +0.03
  falsifier). Capability replay, encoder freeze, replay+anchor each leave Δ≈+0.032…+0.037 (control +0.037). Backbone
  gradient cosines ≈0 (PCGrad dead at backbone level), encoder −0.167 but freezing it barely helps. Regression is
  diffuse (other subs 59%, deletions 23%; `ç` cell retained 0.965) — drift, not targeted overwriting. Weight-merge of
  two single-capability arms loses both plain twins. No checkpoint holds two gated capabilities.

### 2.3 What is negative, inconclusive, or unmeasured

- **Core-lane composition: NEGATIVE for held-out `q` (one parent/seed).** 0.05 vs 0.78 seen, realised as `k`
  (376/434). As PLAN §6.9/§13.5 correct: with no other uvular in training this tests *extrapolation to an untrained
  feature value*, not composition of trained values. A valid core test (each of place/manner/voicing seen elsewhere,
  e.g. held-out `ʒ`/`ɡ`/`b`/`d` cell) has never been run. `sˤ` hybrid advantage is INCONCLUSIVE (hybrid−flat
  +0.10 [−0.06,+0.27] single holdout; probe fails real-speech calibration). Relational parents disagree (+0.08 free
  vs +0.37 bounded) → "true cores needed?" INCONCLUSIVE.
- **Cross-voice access: INCONCLUSIVE, looks partial.** `q` recall 0.61–0.79 (donor voices) vs 0.26–0.47 (host
  voices); hybrid held-out 0.63 vs 0.42. Probe validity under voice shift and speaker similarity are unbounded, so no
  capability claim follows either way. Voice-invariance first readout (unseen ≈ donor; cross-language parent prompts
  collapse PER) is confounded; leakage instrument shipped uncalibrated.
- **Instruments bound every claim.** Modifier detection ≠ identity (probe aligns `zˤ` as recogniser `z`). The `sˤ`
  probe fails on real speech; `q` recall collapses on codec round-trip while signal measures do not move; Tamil floor
  0.479 is INVALID (gated off); hi/xh/yo floors 0.35–0.55 are UNCALIBRATED; ZS1 is PARTIAL (15/23 floors pass,
  synthetic-below-real ≠ success). Retention rests on 12 sentences/language, one recogniser, no listener. Tone and
  quantity are unmeasured. Survivorship (unaligned files in no rate) is now reported, but coverage/bounds discipline
  arrived late.
- **Untested by design:** multi-donor same-feature acquisition, matched-timbre consolidation, speaker-projection
  freeze, reverse composition (`qː`), fast-segment G-ctl, codec ceiling for stops, union retrain vs continuation,
  second-recogniser cross-check, speaker similarity, long utterances (>19 s), CPU/batched serving. Each is listed in
  IDEA_INVENTORY / PLAN with its blocker; §3 prioritises among them.

## 3. Q1 — What is missing toward a universal phonetic backbone

The owner's §0 forbids replacing the problem with an easier one (more languages, per-language fine-tuning, inventory
coverage). Judged against §0's held-out measures — G-lang, G-phone, G-feat, G-ctx, G-ctl, G-cost, with retention as a
constraint — UPB today shows G-cost for *seen* traits and G-phone *marking* for one spreading modifier. It does not
show G-ctl, G-phone with identity, G-feat in the core lane, G-lang with calibrated floors, or falling G-cost with
coverage. My independent reading is that six gaps explain most of that, in causal order. For each I state the
overlooked evidence already in the repository, the hypothesis, and the cheapest discriminator (full preregistrations
in §6).

### 3.1 The loss does not want composition (D1) — and the programme stopped testing it

**Overlooked evidence.** PLAN §13.2 D1 + §13.5 already contain the sharpest diagnosis in the repository: with ~100
distinct phone vectors in training, flow matching is indifferent between computing with feature directions and storing
one template per vector, and templates reach *lower* loss because real speech has allophony and feature interactions.
An additive encoder guarantees a well-formed *input* for an unseen phone; it does not make the backbone's *response*
compositional. The expected symptom — unseen vector realised as nearest trained template (P-snap) — was registered
against the rival P-design, with the confound (well-supported types are vowels, badly supported are obstruents)
explicitly noted. Activation patching since then is consistent: encoder Δ is preserved and amplified early, then
alignment is lost downstream where measurable; host→modified patching attenuates but does not abolish marking until
late layers (HM L18 median retained 0.095) — a distributed/late-binding pattern, not a clean feature direction.

**Why previous work may have missed the implication.** The campaign's centre of gravity moved to EOS/dose forensics
(B1/B2-B/B3/§28, nights 1–3), each correctly falsified, while the D1-targeted arms (I1 feature-group guidance, I6
episodic hold-out, I3 frame grounding) were never queued. The twin term absorbed attention as "the composition loss",
but its pathology (satisfiable by *raising* the plain twin's error; revision 6 moves the operating point, d′ 0.85 vs
1.71, not separation) shows it was never a factorisation pressure — it is a margin on two whole texts. Plain
supervision beating it on twins is therefore not surprising; neither objective penalises the confounded solution.

**Hypothesis (H1).** *Composition will not emerge from the encoder alone at this data scale; it requires training
with partial specifications or held-out episodes so the backbone is evaluated at unseen joint inputs during training.*
Concretely: I1(a) drop each feature *group* (place, manner, laryngeal, secondary, vowel quality) on random segments
so the network learns marginal effects; I1(b) decomposed guidance at sampling, `v(∅)+Σ w_g·(v(g)−v(∅))` with one
*global* weight fixed before reading held-out phones; I6 first-order episodic hold-out (update without one interior
phone, measure on batches containing it). I2 factored tokens alone (four tokens per segment, no fixed-norm sphere)
*permits* composition but, per §13.5, works against the loss optimum — pair it with I1/I6, don't run it alone.
Why it might fail: velocity additivity may not hold for fast contrasts (§3.3); group dropout before a fixed-norm
projection rescales survivors, so I1 needs the norm-balanced interface first (§3.2); episodic training is 2× cost and
high-variance at batch 8.

**Discriminator (0 training first).** G-ctl graded-or-snapping sweep on *existing* checkpoints: move one segment's
input vector along a single feature (`s→z`, `t→d`, `i→u`, plain→emphatic) at fixed norm in ~9 steps, measure the
targeted acoustic property *and* the worst margin over every one-feature neighbour (the §13.5 mandatory control —
for `zˤ`, against `z` *and* trained emphatics, success = worst margin, never an average). Graded + specific →
features are already causal directions; invest in interface/time. Step-like → templates; I1/I6 move first. This test
was specified in NEON_ROUND2 §2 and PLAN §13.4 step 5; it remains the single highest information-per-GPU-hour
experiment in the repository. Cost: generation only, ~0.5 GPU-h.

### 3.2 The interface dilutes what it composes (D2)

**Evidence.** In every trained hybrid checkpoint the modifier term is ~1.75× the core norm; pre-normalisation norm
jumps 3.4→6.0 when the modifier is added; after L2 projection to fixed gain, the base's directional share falls
0.65 (1.25×) → 0.56 (1.5×) → 0.44 (2×). Held-out `zˤ` is about as close to trained emphatics (`rˤ` 0.78, `ðˤ` 0.74)
as to its base `z` (0.74) — by design one feature from each, but the *norm* says "pharyngealised" louder than "z".
Context blocks leak 15–26% of target displacement to neighbours. The seed that lost its base is *not* distinguishable
in encoder geometry from seeds that kept it — dilution is an amplifier, not the sole cause (§13.7 hypotheses a/b/c).

**Hypothesis (H2).** *Group-normalised conditioning (separate norm budget per lane/group, or factored tokens sharing
one position) recovers base identity at trained modifier strength without retraining the backbone's acoustics.*
Why it might fail: if the backbone has learned "emphatic ⇒ non-sibilant" from host confounding (§3.4), rebalancing
the input only moves the operating point; trained hosts that survive 1.5× suggest the backbone *can* hold base +
modifier when it has seen the combination.

**Discriminator (generation only).** On block-C1 checkpoints, rescale the modifier contribution so base:modifier norm
ratio matches trained emphatics' *balanced* equivalent (or sweep `mod_scale` 0.5–1.5 with joint marked+identity
scoring, worst-neighbour rule). §13.4 step 5 already asks: "does identity recover?" If joint count rises above the
80/25/65 seed spread at a *single global* scale, the interface is load-bearing and a norm-balanced encoder retrain
(control + I1, PLAN §13.5 default block ~5.5 GPU-h) is justified. If marking and identity trade 1:1 at every scale,
D2 is demoted and D1/D3 own the failure. Cost: ~0.3 GPU-h. Do not tune scale per phone — that replaces zero-shot by
knob-turning (§13.5).

### 3.3 Time: alignment, frame rate, and why spreading features flatter the claim (D3)

**Evidence.** Phones enter as an unaligned prefix; one attention must find alignment, rate, coarticulation and
realisation. At 12.5 Hz a stop's closure+burst+onset share 1–2 latent frames. The one success (pharyngealisation) is
realised substantially on neighbouring vowels over ~80 ms+ — slow and spreading, nearly additive in Mimi latents.
Trained fast contrasts *are* separated in generated speech by crude measures "at least as well as real" — but those
measures barely separate stops even on raw speech, so the test is weak where it matters. EOS caps show *temporal
stretch* with intact normalised cursor — the model drifts in rate/alignment, then the stop head (fitted to other
states) never fires. Composition and stopping look like two faces of one alignment problem, as §13.2 D3 notes.

**Hypothesis (H3).** *Fast core-lane features (stop voicing, place) need explicit temporal structure — gestural
phases (closure+release tokens, so an unseen affricate = seen phases) and/or monotonic progress supervision feeding
both realisation and EOS — while slow features do not.* A corollary: if Mimi latents do not *preserve* a contrast
(low discriminability after round-trip), no backbone recovers it; if they preserve but do not *add* linearly, a
nonlinear backbone still can — §13.5 keeps ceiling vs mechanism apart, correctly.

**Discriminators (CPU first, decisive).** (a) *Codec audit on real speech*: per contrast (voicing, place, sibilance,
velar/uvular, nasalisation, quantity), discriminability raw vs Mimi round-trip (calibrated ABX / signal measures with
validity gates) and additivity (leave-one-host-out latent-shift agreement). Minutes of GPU, mostly CPU. If `q|k` or
VOT collapses through the codec, retarget claims to the round-trip rate and stop blaming recipes — PLAN §10.2 rows
1–2. The sibilant codec tier is already QUOTABLE (cross recall 0.94); stops are the open case. (b) *Locus check on
existing C1 audio*: is probe evidence on consonant frames or adjacent vowels (per-frame probe output)? If marking
lives only on vowels, the honest claim narrows to "spreading modifiers transfer" and product language must not
promise unseen phones (PLAN §6.2). (c) Only then, I7 (phases + monotonic heads) vs I3 (frame-level feature/signal
heads, gated on an aligner erring ≤25 ms) as *training* arms. Jumping to I7 training before (a) risks building
temporal machinery for a codec ceiling.

### 3.4 The design cannot identify what it claims to test (hosts before languages)

**Evidence.** In G1's seven languages every consonant feature-value pair is carried mostly by *one* dominant phone
(effective hosts 1.0–1.8); by the strict criterion *no consonant is a valid held-out cell* (20 vowels are). The
emphatic+sibilant pair was absent from C1 training; pharyngealised has *0 hosts / 0 tokens* in the G1 pool — Kabyle
acquisition therefore teaches the modifier on `ðˤ` (960 tokens) ≫ `tˤ` (220) and asks it to transfer to sibilants it
never co-occurred with. The working hypothesis in FINDINGS — modifier absorbs the average non-modifier features of
its training hosts, held-out base drifts toward them (non-sibilant when only `ðˤ` trained, voiceless when only
`tˤ,sˤ`) — fits the seed-2 base loss and the `{zˤ,ðˤ}` joint result (marked but base not `z`: decoded `z` 10/150).
Symbol set-cover (5 greedy languages beat 7 on symbols) ignores all of this.

**Hypothesis (H4).** *A feature is learned as a host-independent effect only if the design varies it independently:
≥3 hosts of comparable weight in ≥2 languages per value, with pair/triple coverage, plus an objective/interface that
penalises the confounded solution.* This is PLAN §13.0's organising idea and UPB_S2S_VISION §3; my addition is to
treat it as *falsifiable via G-cost*: steps-to-joint-gate (recall+FA+retention+EOS) must *fall* as host coverage for
that trait grows (French ≤500 in-hull vs Kabyle q 0.576@2k out-of-hull is consistent but n=2 traits). Flat cost curve
⇒ thesis refuted at that coverage; do not add languages to chase averages (§0.5).

**What to change.** (i) Selection objective: D-optimal orthogonal coverage (logdet over the modifier design matrix)
+ minimal pairs + phonotactic/prosodic/speaker terms under STIT QC, retrospectively validated on ZS1/G1 correlations
*before* prospective micro-pools (VISION addendum). The shipped coverage tool measures the naive layer only.
(ii) Micro-pools: 15–45 min/language stratified by contrast×host×length×tail, per-speaker caps (Mynah's lesson:
5 h/6 readers never followed text; 14 h/65 readers did), instead of Zipfian dumps that overexpose. (iii) Balanced
masked hold-outs on the *current* anchor recipe (remove interior phones `ɡ/b/d` whose values survive elsewhere;
mask loss on held-out frames if row loss >10%) to create valid core cells without a new anchor. (iv) Multi-donor
same-feature acquisition (Kabyle + Arabic `q/ħ`/emphatics) — IDEA_INVENTORY rank 3, blocked on an admitted Arabic
manifest, still the decisive "variety with redundancy" test. Why it might fail: collinearity persists even at 3 hosts
if hosts share voicing/place; D-optimal selection overfits the transferability score T (falsified if rank correlation
with ZS1 outcomes <0.55 or ≤ symbol coverage +0.15, §13.4 step 3 — compute T *before* scoring ZS1, controlling for
nearest-neighbour cosine and vowel/obstruent stratum).

**Continue vs new anchor.** Default continue+measure. A new English-foundation anchor must beat continued W2 on
*held-out* G-measures at the same gates, with spanning-validated selection and a measured cost curve (VISION §4).
My judgement: do not retrain an anchor until §3.1–3.3 discriminators say whether the bottleneck is objective,
interface, time or codec — otherwise the new anchor re-encodes the same confounds at 8k-step cost. The one exception
is the *union-retrain control* (§3.6), which is an experiment about continuation economics, not a new anchor claim.

### 3.5 The prompt is a second language input (D4)

**Evidence.** Training/evaluation prompts come from the same speaker/language/corpus (often the same recording's
start). The backbone can read language from the prompt whatever FiLM says, and partition by corpus — predicting poor
cross-speaker realisation and corpus interference (Swahili, the largest replay share, loses most when Kabyle — also
Common Voice — is added; S2 in PLAN §2). Mynah's independent evidence is stark: one English voice for all languages
gives German Omni WER 0.35 vs 0.07 with a German voice (Italian 0.34/0.18, Czech 1.03/0.26). UPB's same-speaker
evaluation therefore flatters every panel. Language is also readable from phonotactics, so dropping FiLM alone makes
the model average broad-symbol realisations (§13.5 D4 addendum).

**Hypotheses (H5a/b).** (a) *Prompt decoupling* (I4): prompts from other utterances/languages with channel
perturbation, loss balanced across languages, optionally a penalty for language decodability from the prompt pathway.
(b) *Transcribed prompt* (I5): give the prompt's own phones beside its audio, so the prompt becomes an aligned
example of *this speaker/language realising features* — language as context. I5 needs no new data (every utterance
has phones); its zero-shot score counts only with a *seen-language* prompt (unseen-language transcribed prompt =
in-context adaptation, reported apart). Why they might fail: I4 may hurt voice cloning (speaker info and language
info share the prompt latents); I5 doubles prefix length and may teach copying over synthesis.

**Discriminator (generation only).** Same texts × {same-speaker, other-speaker same-language, other-language,
other-corpus} prompts + null-language, on G1 and one acquisition arm. If realisation (per-phone errors, contrast
cells) moves with the prompt more than with the text features, I4/I5 precede any new anchor. Pair with probe-validity
under voice shift on *real* native speech of hosts that have the phone (Arabic `q/ħ`) — without it cross-voice stays
INCONCLUSIVE forever. Cost: ~0.5 GPU-h + CPU calibration. Also adopt a default cross-speaker condition on every
future panel (PLAN §6.7): generation minutes, removes a flattering assumption permanently.

### 3.6 Continuation may be a false economy; retention is drift, not conflict

**Evidence.** The anchor cost 8,000 steps (~80 min); a 4,000-step continuation costs half that and buys forgetting,
RAW/EMA puzzles and stop regression. EMA restarts on fork (decay 2/11 at step 1 → parent EMA forgotten at once),
LR is constant by default, encoder trains at 20× backbone LR, donor/replay share one RNG stream. Overexposure
signatures (TF memorisation absent at half dose yet free-running PV still fails; generations *faster* than real
speech, 10.2–10.9 vs 8.27 phones/active-s, RMS drifting up) implicate teacher-forcing/free-running mismatch +
untrimmed tails (trailing non-speech mean 0.32–1.16 s by language, max 8.1 s; Yoruba longest tails, worst stopping)
at least as much as "catastrophic forgetting" in the classic sense. Gradient-conflict tools are dead on arrival
(backbone cosines ≈0). Literature agrees replay beats merging/EWC for spoken models, with TTS stage the worst
forgetter (Hsiao et al., Interspeech 2025) — but UPB's replay *composition* is already falsified as a stabiliser,
so the lever is not "more/balanced replay rows".

**Hypotheses (H6a/b/c).** (a) *Generations as retrains*: at this scale (22 h pool), joint retrain on the union
dominates sequential continuation at matched total compute. (b) *Function-space retention*: selective distillation
(velocity/hidden matching to the stage-start parent on replay rows) or soft preconditioning `(I+λC)⁻¹` in early/mid
layers (ARCH-03, recovered night-3) beats row replay because drift is diffuse in function space. (c) *Isolate-then-
consolidate*: temporary low-rank packs per capability (Neon H4 gated LoRA/FiLM, shelved 2026-11-30 because soft gates
are never exactly zero) folded by a *joint* consolidation pass with gates — but only as a training scaffold, never
as per-language inference adapters (§0.2). Why they might fail: (a) retrain cost grows with the pool and forfeits
the "acquire cheaply" story if pools reach 100 h+; (b) distillation anchors the student to parent errors incl. EOS
drift (guided combination unanchored in current trainer — objective3 records the limit faithfully); (c) H4's
bit-exact-at-gate-0 claim was correctly demoted; any pack scheme must prove *measured* preservation, not structural.

**Discriminator.** Matched union-retrain vs best continuation: same data contract (trimmed targets), matched compute
(anchor 8k + continuation 3–4k vs union at 8k and 11–12k), matched sampling, two seeds, cross-speaker panel (PLAN
§6.9 fair comparison). ~2 GPU-h for one seed first. If retrain ≥ continuation on acquisition+retention+EOS, Track S
becomes "dose and selection for retrains" and sequential-acquisition research narrows to the genuinely incremental
case (old data unavailable). In parallel, CPU-only: Swahili phone-level confusions under Kabyle vs French donors
(S2 discriminator: donor-specific interference vs pool re-reading) — owed since PLAN §3.2, still free.

### 3.7 Smaller overlooked items with outsized leverage

- **Broad vs narrow transcription.** One IPA symbol, several realisations. Without narrower phones or a declarative
  *Lightweight Language Profile* (zero-parameter broad→narrow rewrite + timing table, VISION §5), zero-shot languages
  test phonotactics, not features — and fluent-wrong-phones pass PER while failing cells. Triage every candidate
  language with a 0-training diagnostic (50–100 sentences, frozen backbone, per-phone seen/unseen split): in-hull →
  profile only (needing training = misclassified); out-of-hull → titrated acquisition logged on the G-cost curve.
  German/Spanish zero-shot synthesis with G1 costs minutes and has never been read with calibrated floors + human
  spot-check (Kinyarwanda synthetic-below-real shows floor comparison alone is untrustworthy).
- **Punctuation/prosody data contract.** None of 11,412 transcriptions carries punctuation; the owner hears weak
  pauses. Inference split-and-join is a stopgap. The next anchor's contract (punctuation tokens + untrimmed-vs-trimmed
  silence decided *together*) matters more than A1's typed-boundary tensor, which is active but not relocatable
  (removing events lengthens output). A1 should not be iterated until M1/M2 pause measurers pass human-fixture
  calibration (night-2: CTC blank inflation vs spillover have opposite signs — never pool).
- **Interaction dropout without rescaling** means inference uses the 70% state; rescaling would change every parent
  (NRA-01, correctly rejected as a "bug"). But the interaction term's *causal* role is still unread: causal table
  shows marking survives without it (0.69 vs 0.73). Freeze-interaction acquisition is a one-flag arm *only if* patching
  implicates it — don't spend GPU-h speculatively.
- **Drifting objective.** Kyutai (Sep 2026) matches LSD with drifting at same inference cost, no JVP in training.
  For UPB this is a *trainer* opportunity (cheaper/stabler continuation?) not a composition fix. Worth one matched
  smoke *after* D1–D3 discriminators, not before; changing the sampler and the science at once confounds both.
- **Second recogniser + listeners.** Every retention/identity number rests on one probe family. A second phone
  recogniser family as cross-check, 50 sentences/language panels, and native/trained-listener ABX on claim-carrying
  contrasts (emphatic vs plain; Swahili before/after) are CPU/owner-time, not GPU-h — and without them G1's hi/xh/yo
  rows decide nothing. STIT owns calibration; UPB should gate Track S promotions on it, as VISION Stage B requires.

## 4. Q2 — What Mynah-S2S can reuse from UPB (and vice versa)

Mynah-S2S is a runtime, UPB is representation research, STIT is measurement ([ECOSYSTEM.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/ECOSYSTEM.md)).
The boundary — only a *published release* crosses from UPB to Mynah, never a training tree — is correct and this
section respects it: everything below is either (a) science/method Mynah can adopt in its own code today, or (b) a
future release interface. No UPB-native loader exists in Mynah today (G0 `v0.1.0` encoders over frozen Mixed23 only);
that gap is itself a finding.

### 4.1 Mynah in one page (for UPB readers)

- **Hybrid engine (recommended).** Ears: NVIDIA Nemotron 3.5 ASR Streaming 0.6B (24-layer cache-aware FastConformer,
  1024-d, RNN-T) + Tyger turn-taking GRU (3 layers × 768, 14M) reading layer-15 features. Crucially, GRU features come
  from an 8 s *window* re-encode (lookahead 0) every 320 ms hop, because streaming features were measured and rejected
  (`p_end` 0.72–0.88 streaming vs 0.89–0.98 window; 1/4 vs 4/4 endpoints on the Italian track,
  [DESIGN.md](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/hybrid/DESIGN.md) §1). Rules: endpoint
  `p_end≥thr` (per-language, 0.915–0.975) ×2 frames, barge `yield≥0.4` ×2, backchannel `bc≥0.4` ×2 + 1.2 s refractory,
  plus continuation-hold, silence fallback, echo-aware barge assist, and an offline second ASR pass on uncertain turns
  (≤480 ms wait; fired 15/45 turns, recovered 7). Controller is single-writer with epochs (barge > cancel > tool >
  text > …). LLM: Qwen3.5-4B int8 on a bespoke batched engine (CUDA graphs); tools run async with holding phrases,
  reminders, 10 s timeout + apology; spoken-number grounding repairs codes the LLM garbles. Talker: one phoneme-input
  Pocket model (EU14 `eu14-s9-15000`, 14 languages, stress kept) by default; legacy per-language 4-bit deltas optional.
  Single-process runtime (`--runtime single`) batches ears/LLM/talker with cohort gather (120 ms), continuous
  batching, CUDA-graph decode, KV rebasing. Measured: ~21.6 GiB peak (phonemes, 8 sessions), ears 160–240 ms behind
  real time at median under load. Hybrid-african swaps in Omni CTC v2 whole-turn ASR (ears' ASR lacks prompts for most
  African languages) + AfriqueQwen-4B + tool LoRA.
- **VoiceChat profile.** NVIDIA VoiceChat 11B unchanged (Perception 0.61B + Thinker Nemotron Nano 9B hybrid Mamba-2/
  Transformer + EarTTS Gemma-3-style 28L with 8-pass RVQ refinement + RVQ codec 31×1024), on a multi-session rendezvous
  engine with fc_merge and a call guard. English only, 42–46 GB, round p50 ~130–170 ms, *not* stably real-time at 4
  sessions with tools ([benchmarks.md](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/docs/benchmarks.md)).
  Its lessons — valid tool JSON ≠ grounded speech; resume contract decides loops/chains; per-session random streams
  under batching — are runtime science UPB should not re-learn.
- **Phoneme TTS lineage.** EU14/AFR7/Mixed23 were built by *staged supervised expansion* on Kyutai's trainer with a
  Unigram IPA tokenizer (table reset at stage 1): EU14 170 h / 15k×32 draws, Mixed23 23 languages in one model
  matching both specialists. Lessons recorded in Mynah and mirrored in UPB Track S: varied readers with per-speaker
  caps, grow by stages keeping best-not-last, evaluate in native voice, G2P = part of the model (espeak-ng 1.51 pinned).

### 4.2 UPB → Mynah: reuse now (no UPB release needed)

| UPB discovery | Mynah application | Effort / risk |
|---|---|---|
| **EOS head drifts with backbone states; refit on free-running trajectories, never train from a refitted checkpoint** ([EOS_PLAYBOOK.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/EOS_PLAYBOOK.md) §§2–3,7). Head grafts inert but *refit* (new linear map on own states) is the procedure that fixed Mixed21/Mixed23 (caps →0, trail 5.3→3.4 s). | Add dump→label→fit→offline-replay→free-running-confirm to every phoneme-talker stage freeze (`labs/phoneme_tts/freeze.py`). Fit must cover served regimes (cfg 2, temp 0.3, short+long, every language). Gate on short-utterance stratum (≤16 phones: empty/last-phone/cap/trail + first-3-step logits). | Medium (tooling exists in UPB/STIT; needs Mynah sampler adapter). Low risk: head-only, acoustics untouched. |
| **CFG/EOS coupling is intrinsic, not tail-only.** Decoupled (flow 1.5, EOS 2) rescues caps but fails PER/tail-deletion gates; coupled sweeps all fail §23. | Do not tune Mynah's `--phoneme-cfg` to fix stopping. Log cond/uncond EOS logits in traces; if caps appear per language (expect nasal-final FR/PT worst), fix via head refit / data tails, not guidance. Two-branch text guidance (tv3) protects onsets vs joint-3 — relevant if Mynah raises guidance for intelligibility. | Low (tracing + discipline). |
| **Untrimmed tails teach late stopping; measure stopping apart from PER.** Training trails 0.3–1.2 s mean predict cap rates by language. Fragment donors trade caps for PER. | Audit MLS/FLEURS/CV target tails per language with STIT `speech_bounds`/`eos_margin` before next phoneme stage; record trim in the stage receipt; stratify eval by final-phone class (nasal vowel vs obstruent). | Low (CPU). |
| **Prompt-target contract + prompt preparation.** Target-as-prompt replay damaged other languages +0.07…+0.16 PER (corrected replay: −0.021); speech-window + safe gain fixed caps; prompt level/trail cause most parent caps. | Enforce continuation/independent-utterance prompts in `prepare_*.py` (check with STIT training-contract); keep Mynah's 5 s prompt encode but add level/window QC (`stit.prompt_quality`) and cache invalidation on QC fail. Corpus voices never as public prompts. | Low. |
| **Fail-closed frontend provenance.** UPB requires per-row effective frontend, version, table/rewrite hashes, raw/normalised orthography + IPA hashes, fallback status; unknown route = visible non-authoritative, never silent substitution. | Mynah's lexicon chain ([frontend.py](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/hybrid/tts/phonemes/frontend.py): table → parts → compound → code-spelling → rule tables → English table → letters) is robust engineering but *silent* fallback to English/letters hides G2P gaps. Add per-word route tracing (already have OOV counters — promote to span attributes), pin espeak-ng 1.51 check to `require=True` in production, and treat `CANDIDATE_RULE_EXECUTION_CLEAN` vs MIT-verified distinctly for v2 tables. | Low. |
| **Contrast evaluation: recall + twin FA + joint identity + codec ceiling.** WER gap (Mynah default: delta 0.037 vs phonemes 0.096 mean) cannot see fluent-wrong-phones, twin damage, or codec-blurred contrasts. | For each new phoneme language, add 2–3 calibrated STIT cells (e.g. DE `ç|x`, IT stress minimal pairs, FR nasal vowels) with Real→Real + codec tiers before claiming the language. Report per-language, never macro-hidden. Reuse `stit.identity` (one-vs-rest + deletion accounting). | Medium (calibration per cell). High value: catches what WER misses. |
| **Dose curves, RAW+EMA, equal-exposure comparisons.** UPB measures 100/250/500/1k/2k/4k; Mynah stages run to 11–15k keeping best checkpoint by val loss. | Log steps-to-FLEURS-gap per language at fixed checkpoints; compare equal-steps *and* equal-donor-seconds when changing data mix. Watch for UPB's overexposure signature (val flat, free-running PER/caps worse) — val loss alone missed it in UPB. | Low (logging). |
| **Trainer telemetry traps.** Learned log-variance drift, joint-norm clipping, EMA restart on fork, shared donor/replay RNG. | Audit Kyutai trainer config in `labs/phoneme_tts` for equivalents before next stage; at minimum log per-group grad norms + clipping share and state EMA handling on `--from` resumes in the stage receipt. | Low (audit). |
| **Activation patching as talker debugger.** Encoder Δ preserved early, lost downstream; early/mid backbone (L0–17) holds both acquisition and EOS drift. | When a phoneme language regresses, patch prefix/layer ranges between stage checkpoints (same-checkpoint counterfactuals first) instead of re-training blind. Tools: UPB `experiments/r9` capture/patching, STIT activation Δ-analysis. Experimental — diagnostic only. | Medium. |

A non-transfer is worth stating: UPB's twin/contrast objective, hybrid encoder arms, and acquisition scopes are
*research instruments*. Mynah should not adopt them as serving defaults without the matched comparisons Track S
requires. In particular, do not replace Mynah's Unigram-IPA tokenizer talker with UPB's feature encoder on the basis
of marking results — seen-language PER ties, and the feature encoder's value (if any) is held-out generalisation,
which Mynah's staged supervised recipe does not need for its current 14+7 languages.

### 4.3 Mynah → UPB: reuse now

- **Serving.** UPB's evaluator is single-item offline (RTF 0.166 measured once, no batching/CPU figure). Mynah's
  Pocket runtime ([own.py](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/hybrid/tts/pocket/own.py): bit-exact
  port, w4/w8 weight-only kernels, CUDA-graph decode, continuous batching with per-row KV + rebasing, one host sync
  per frame) is the obvious inference export target for any G2 candidate — via a *published release* loader, not by
  importing Mynah into UPB. UPB should specify its export contract (encoder config + feature schema version + IPA
  normalisation) so Mynah can implement `UPBEncoder → prefix` beside its SentencePiece path. Until then, UPB speed/memory
  claims should cite Mynah's measured Pocket numbers as the serving ceiling, labelled as such.
- **Staged-expansion operations.** Per-speaker caps, best-not-last freezing, native-voice evaluation, word-table
  lexicons (310k words/language, 694/697 agent words covered live) — UPB Track S should copy the *operations* (not the
  tokenizer) for its replay/acquisition banks. Mynah's `build_lexicon.py` pattern (offline G2P over transcripts +
  wordfreq + numbers/letters) is directly reusable for UPB profile languages (§3.7).
- **Duplex/runtime lessons for UPB evaluation.** Per-session RNG streams, batch-invariance checks at temperature 0,
  cohort gather windows, overload refusal over collapse — UPB's panel generations should adopt batch-invariance as a
  regression gate (same latents solo vs batched) before any batched readout is trusted. Mynah's `test_phoneme_batch.py`
  is the template.
- **Tool-grounding discipline.** Mynah grounds spoken codes against what the caller said (anagram/edit-distance ≤2,
  unique only) because every LLM garbles them. UPB's future ASR (VISION Stage B) will face the same failure on names/codes;
  phonetic grounding (§5.4) is the feature-space generalisation — design the STIT identity fixtures to include codes now.

## 5. Q3 — A novel lightweight multilingual full-duplex S2S

### 5.1 What "lightweight duplex" must beat

Three reference points, all measured in the repositories or their cited cards:

- **Mynah hybrid cascade (today's best lightweight option).** ~0.65B ears (638M Nemotron frozen + 14M GRU) + 4B LLM
  (int8) + ~0.32B Pocket talker; ~20 GiB for 8 sessions on one GPU; 80 ms steps, 320 ms ASR hops, endpoint latency set
  by per-language thresholds + continuation hold (0.8 s) + optional second pass (≤480 ms). Strengths: interchangeable
  LLM, first-class tools, 15 languages, inspectable traces. Costs: *two* encoder passes per hop (streaming + 8 s
  window, the latter ~half of every 320 ms in the fp32 cohort), sentence-chunked talker (first audio waits for a
  sentence), transcript bottleneck (prosody/phonetics discarded before the LLM), GRU trained on English with
  per-language threshold patches, barge yield slow off English (needs echo-aware assist).
- **VoiceChat 11B (heavy duplex).** One model, true frame duplex, native tool channel — but 42–46 GB, English only,
  EarTTS 8 refinement passes/frame over 31 RVQ codebooks, round p95 >160 ms at 4 sessions, call cycles 11–15 s.
  It proves frame duplex + tools is possible; it does not prove it needs 11B or discrete RVQ.
- **Moshi/Hibiki (unified duplex research line).** 7B Temporal Transformer + Depth Transformer over parallel Mimi
  streams (12.5 Hz × 8 codebooks, split-RVQ: 1 semantic + 7 acoustic) + inner-monologue text; 160 ms theoretical /
  ~200 ms practical latency; Hibiki 2.7B does streaming translation. Strengths: single clock, always listening+speaking,
  text stream grounds audio. Costs: discrete-token depth modelling, 7B trunk, dialogue data at scale, tool use bolted
  on (MoshiRAG free-text retrieval, no schema).

Freeze-Omni (frozen 7B LLM + streaming encoder/decoder adapters + chunk-wise state prediction) is the closest
published pattern to what I propose below, with one difference: it bridges speech to a *text* LLM via learned adapters
over codec tokens. UPB suggests bridging via *interpretable phonetic features* instead — cheaper to control, easier to
calibrate per language, and shared with synthesis. Whether that helps or hurts intelligence is the central open
question of this section; I argue it helps *conversational* intelligence (timing, grounding, repair) even if it is
neutral for *knowledge* intelligence (which stays in the interchangeable LLM).

Design constraints I impose (from the brief + repositories): one frame clock at 80 ms (Mimi 12.5 Hz = Tyger frame =
Pocket frame — they already coincide; exploit it); LLM interchangeable and frozen-able (Mynah's plugin contract);
multilingual from few representative languages (UPB §0, not 50-language pretraining); full duplex (listen while
speaking, barge-in, backchannels) without waiting for sentences; fits a 24 GB GPU with several sessions (Mynah's
current envelope); every phonetic claim calibratable in STIT.

### 5.2 Variant A — Phonetic-bottleneck duplex (recommended first prototype; DESIGN)

```
mic 16k ─► Nemotron encoder (streaming, cache-aware) ─┬─► RNN-T transcript ───────────────► LLM (slow loop)
                                                      ├─► Feature head: soft schema-v3 posteriors @12.5Hz
                                                      │     + prosodic residual (F0, energy, voicing, rate)
                                                      │            │
2nd ear (agent as played) ─► same encoder (shared) ───┴─► Duplex controller (GRU/SSM, ~15M)
                                                                 │ endpoint / yield / backchannel /
                                                                 │ progress / repair signals @80ms
LLM text (streaming tokens) ─► Normaliser ─► G2P → feature sequence ─► Pocket/UPB talker (FlowLM + Mimi)
                                                                 ▲            │
                                            monotonic progress ──┘            ▼ speaker 24k
```

- **Ears, one pass.** Keep Nemotron streaming (k=3, 320 ms chunks) for the transcript. Add a *feature head* on an
  intermediate layer (start at layer 15, where Tyger reads) trained on *real, receipt-clean speech* mapped to schema-v3
  features (VISION Stage B arrow, inverted correctly: train on real speech first, never primarily on UPB synthesis —
  echo-chamber risk). Output per 80 ms frame: soft posteriors over core events + modifiers + tone, plus state
  (known/unknown), plus a *constrained prosodic residual* (a few dims: log-F0, energy, voicing prob., local rate) so
  the bottleneck does not have to smuggle prosody through segment features. This head doubles as STIT's calibrated
  evaluator (same features judge synthesis), closing UPB's instrument gap as a side effect.
- **Controller on features, not opaques.** Replace/augment Tyger's GRU input (layer-15 1024-d ×2 channels + energy)
  with (feature posteriors ×2 channels + prosodic residual + talker progress + LLM state bits). Same GRU size
  (3×768) or a small SSM; same three heads (endpoint/yield/backchannel) plus two new ones: *progress* (how far through
  the agent's planned phrase, for barge bookkeeping) and *repair* (user is correcting/negating — phonetically, a
  short high-energy onset during agent speech that is *not* a backchannel). Train on existing Mynah session tracks
  (Italian 52 s track + e2e callers) with Tyger's labels distilled, then fine-tune thresholds per language *in feature
  space* — final lengthening, absence of reduction, intonational boundary cues are feature-visible and should transfer
  better than opaque English features. Literature supports the bet: in VAP investigations phonetic information has the
  largest impact on turn/backchannel prediction, F0 less (Ekstedt & Skantze); listeners project turn ends from
  segmental + intonational cues before silence arrives.
- **Talker on the same features.** LLM text → normaliser (Mynah's, unchanged) → G2P → schema-v3 feature sequence →
  UPB encoder path (or Mynah SentencePiece path as control) → Pocket FlowLM. Feed the controller's *monotonic
  progress* (attention-derived, I7-style: a few supervised monotonic heads; progress + end-of-text flag → EOS) back to
  both talker stopping and controller barge logic, replacing the fragile standalone EOS head as the *system* stop
  signal (keep the head as a safety cap). Stream LLM tokens *progressively* (commit up to `split_safe`, Mynah's Flash
  chunker policy) instead of sentence-chunked, so first audio does not wait for a full sentence; Pocket's prefix is
  already incremental — the sentence chunker is policy, not architecture.
- **Why shared features help conversation.** (i) *Turn-taking*: endpoint cues (final lengthening = quantity features
  stretching, boundary tone = tone-lane movement, reduction absence = full vowel quality maintained) are explicit
  inputs, not buried in 1024-d states; per-language differences become *profile* differences (which cues the language
  uses) rather than threshold hacks. (ii) *Backchannels*: phonetically minimal (nasal murmur, short vowel) — the
  controller can *generate* them via the talker with a 2–3 segment feature sequence without invoking the LLM, and
  *recognise* user backchannels vs barge attempts by feature content (continuant nasal vs obstruent onset), fixing
  Tyger-rule + word-list fragility. (iii) *Interruptions*: yield should depend on *both* channels' phonetic state —
  is the agent at a phrase boundary (progress + boundary features) and is the user onset speech-like (feature
  posteriors rising) vs noise/echo? Today yield reads opaques + energy and needs ASR-word confirmation; features give
  a faster, language-leaner signal. (iv) *Grounding/repair*: names/codes the ASR garbles can be matched in feature
  space (phonetic edit distance over posteriors) against tool-argument candidates — generalising Mynah's anagram fix
  from orthography to pronunciation, and letting the talker *re-pronounce* the user's own realisation via transcribed-
  prompt conditioning (§5.4). (v) *Efficiency*: feature frames are ~130 soft dims vs 1024; controller + feature head
  are negligible beside the encoder; killing the 8 s window re-encode (by training the controller on *streaming*
  features — phonetic supervision may stabilise what opaque fine-tuning did not) saves ~half the ears budget.
- **Why it might fail.** The bottleneck may discard exactly what turn-taking needs (voice quality, breath, overlap
  timbre) or what the LLM needs (lexical tone minimal pairs if tone posteriors are poor; Yoruba tone is unmeasured in
  UPB today). Feature-head errors cascade into both controller and (via G2P mismatch) talker evaluation. Training the
  head needs aligned feature labels — forced alignment on receipt-clean data only, aligner error ≤25 ms gate (I3
  discipline) — non-trivial data work. And if G-ctl (§3.1) shows features are *not* causal in the backbone, the talker
  side of the shared space is decorative; the ears/controller side could still win, but the "one space" story weakens
  to "features for control, tokens for synthesis" — still useful, less elegant.

### 5.3 Variant B — Single-trunk continuous duplex (bolder; DESIGN)

Reuse *one* Pocket FlowLM transformer (24L, 302M) as the duplex trunk in Moshi style but with CALM *continuous*
latents instead of discrete RVQ: per 80 ms frame the trunk consumes [user Mimi latent (32-d, projected), agent
previous latent, text/feature token (inner monologue)] and emits [next agent latent via LSD/drifting head, text token,
duplex heads (endpoint/yield/bc/progress)]. No Depth Transformer (continuous head replaces 8-codebook depth modelling);
no separate EarTTS (the trunk *is* the talker); no separate perception transformer (Mimi encoder + trunk replace
Nemotron for the *duplex* path — keep Nemotron RNN-T as an optional transcript sidecar for the LLM until trunk ASR is
calibrated). The interchangeable LLM bridges via text: trunk drafts inner-monologue tokens, external LLM (Qwen-4B
today) can *steer* by injecting/rewriting upcoming text tokens (like VoiceChat's forced tool-response injection, but
at Pocket scale and with Mynah's call guard + resume contract reused verbatim).

Parameter sketch: trunk 0.32B + Mimi enc/dec ~0.03B + LLM 4B (int8) ≈ Mynah hybrid envelope, minus Nemotron 0.64B if
the sidecar retires. Latency sketch: one trunk step/frame (Mynah already CUDA-graphs this step; w4 kernels exist) +
Mimi decode batched every N frames — Moshi's 160–200 ms is the target, without 7B weights to stream. Training sketch:
stage 1 trunk as TTS (UPB recipe, exists); stage 2 trunk as listener (feature/transcript heads on real speech, TTS
frozen); stage 3 duplex fine-tune on *simulated* duplex (existing Mynah demo dialogues + TTS-rendered callers with
known transcripts, overlaps mixed at controlled SNR) with LLM frozen (Freeze-Omni discipline). Why it might fail:
0.32B may be too small to listen+plan+speak jointly (Moshi needed 7B for dialogue quality; but Moshi's trunk *is* the
LLM — here the 4B LLM carries knowledge/tools, the trunk carries phonetics/timing, a different split); continuous
duplex training is unstable without careful history-noise (UPB has the flag, untested for duplex); simulated overlaps
may not transfer to real barge-ins (no AEC in either project today — client echo cancellation assumed).

Variant B is the "genuinely novel compact S2S model" the brief asks for. Variant A is how to de-risk it: A proves
features carry duplex control; B asks whether one trunk can carry everything. Do not start with B.

### 5.4 Variant C — Two clocks (fast phonetic loop, slow semantic loop; DESIGN, composes with A)

Split by *timescale*, not by modality. Fast loop (80 ms, GRU/SSM + Pocket, *no LLM*): backchannels, continuers
("mh", "sì", "ok" in-language feature sequences), holding-phrase *prosody* (stretching, level tone while tools run),
barge yield (fade agent gain within 1–2 frames on yield head, before ASR confirms), echo-aware gating. Slow loop
(LLM, token/sentence rate): content, tools, repair decisions. The fast loop *generates speech* the LLM never wrote —
beyond cascade, where every agent phoneme currently descends from LLM text (holding phrases included). Human precedent:
backchannels and turn projection run faster than lexical planning; VAP models predict joint voice activity without
transcripts. Implementation on Mynah today: controller already emits BACKCHANNEL intents that play canned audio
outside history/2nd ear — replace canned audio with *generated* feature-short utterances in the session voice
(Pocket, 2–4 frames prefill), and let yield fade playout gain immediately (playout already releases exact 80 ms/step
with an exact played cursor — the hook exists). Risk: fast-loop speech the LLM didn't author can contradict slow-loop
content (a warm "certo!" before a tool says no). Mitigate by restricting fast vocabulary to *non-committal*
continuers per language (profile-declared), traced as `fast.*` events, never in history — Mynah's holding-phrase
precedent (spoken, not historied) already accepts this contract.

Two more composable mechanisms, both from UPB's shelved ideas, both cheap to prototype in Mynah:

- **Transcribed-prompt pronunciation memory (I5 for S2S).** When the user says a name/code, store its feature-posterior
  trace; when the agent must say it back (tool result, confirmation), condition the talker on that trace (prompt latents
  + feature transcript) instead of G2P-from-ASR-text. This attacks Mynah's #1 tool failure (garbled codes) at the
  phonetic level and gives accent-matched confirmations for free. Falsifier: A/B on e2e store dialogues — code
  confirmation WER (Omni on agent audio) with G2P-text vs pronunciation-memory conditioning.
- **Decomposed-guidance conversational controls (I1b for S2S).** If I1 training ever runs, single-feature velocity
  steering gives runtime knobs (question rise, emphasis, rate, careful-vs-casual realisation) without LLM prompting or
  SSML. In duplex, the *controller* turns these knobs (e.g. yield-signalling fall + lengthening when the agent intends
  to cede the floor) — the agent *performs* turn-yielding phonetically instead of merely stopping. SPECULATIVE until
  G-ctl passes; listed so the I1 training design, if funded, logs the heads S2S would need.

### 5.5 What not to build

- **A bigger cascade with UPB swapped in as talker.** Replacing EU14 (Unigram) with G1 (features) inside Mynah hybrid
  unchanged buys nothing measured (seen PER ties; G1 stops worse; 7 vs 14 languages) and costs a loader + regression.
  UPB talker adoption waits for a promoted generation that beats EU14 on Mynah's own FLEURS-gap + contrast cells +
  EOS gates — Track S's promotion gates, applied cross-project.
- **End-to-end duplex fine-tuning of VoiceChat for multilingual.** 46 GB English model, multilingual adaptation
  explicitly unsolved in Mynah's research summary, data/compute far beyond DGX budget. Keep VoiceChat as the tool-channel
  reference, not the product path.
- **Per-language duplex adapters as the answer.** Violates UPB §0 and repeats delta-package sprawl at the controller
  level. Language differences belong in *profiles* (G2P tables, cue weights, continuer vocabularies) over shared
  weights — falsifiable by G-lang with profiles only (§3.7 triage).

## 6. Prioritised falsifiable experiments

Ordered by information per GPU-hour. Every training entry still needs preregistration + independent review + owner GO
per AGENTS.md; generation-only/CPU entries need preregistration + review. Costs are DGX GB10 estimates from recorded
loop times (~0.12 GPU-h/500 steps; panel generation ~0.2 GPU-h). "Decides" names the hypothesis branch; thresholds are
starting points for preregistration, not gates to weaken after seeing results.

### Tier 0 — CPU / existing audio (0 GPU-h; do first, in parallel)

| # | Experiment | Decides | Pass / falsifier (to preregister) |
|---|---|---|---|
| E0a | **Codec audit**: per contrast, discriminability (ABX/AUC) raw vs Mimi round-trip on real speech + latent-shift additivity (leave-one-host-out cosine). Contrasts: stop voicing/VOT, place, sibilance, `q\|k`, nasalisation, quantity. | H3 ceiling vs mechanism. | Contrast *preserved* if round-trip AUC drop ≤0.03 and recall within 0.05 of raw (sibilant precedent: cross 0.94, ΔFA +0.01). If stops collapse → retarget all core-lane claims to round-trip rates; I7/I3 re-scoped. |
| E0b | **C1 locus**: per-frame probe evidence on existing held-out `zˤ` audio (consonant vs vowel windows). | "Spreading only" vs consonant realisation. | If marking evidence is vowel-only at trained strength → narrow claim per PLAN §6.2; consonant+ vowel → keep composition reading (EXPLORATORY until listener). |
| E0c | **Transferability T retrospective**: compute T (leverage × codec discriminability × latent additivity × phonotactic divergence) for ZS1 types *before* rescoring; rank vs outcomes, controlling for NN cosine, stratified vowel/obstruent. | H4 selection objective. | T *supported* if Spearman ≥0.55 and ≥ symbol coverage +0.15 (§13.4); else falsified — do not select micro-pools by T. |
| E0d | **Swahili confusions** (phone-level, Kabyle vs French donors) + **tail audit** (STIT bounds per language/donor). | S2 interference source; EOS data share. | Donor-specific confusion pattern → interference; shared pattern → pool re-reading/overexposure. Informs E3 design either way. |
| E0e | **Mynah ears offline**: train a *linear/GRU probe* for endpoint/yield/bc on (i) streaming layer-15, (ii) window layer-15, (iii) SSL/feature posteriors, on existing session tracks (Tyger labels). No serving change. | Variant A feasibility; window-pass necessity. | If (iii) ≥ (ii) −0.02 AUC with 1 language's thresholds transferred to another → feature controller viable; if (i)≈(ii) with phonetic aux loss in a *later* fine-tune design → window pass removable. CPU/small-GPU. |

### Tier 1 — Generation only on existing checkpoints (~0.3–0.6 GPU-h each)

| # | Experiment | Decides | Reading |
|---|---|---|---|
| E1 | **G-ctl sweep** (§3.1): single-feature interpolation at fixed norm, 4 pairs × 9 steps, worst-neighbour joint scoring + signal measures, 2 parents (hybrid + flat) × cross-speaker prompts. | H1 vs interface/time. Graded+specific → features causal. | *Supported* if target property moves monotonically (Spearman ≥0.8) with worst-neighbour margin >0 at trained strength in ≥3/4 pairs; *snapping* if step function / neighbour wins. Branch per PLAN §13.5 rules. |
| E2 | **Norm-balance test** (§3.2): `mod_scale` sweep on C1 checkpoints, joint marked+identity, single global scale. | H2. | Identity recovers above seed spread at one scale → fund norm-balanced retrain design; 1:1 tradeoff → demote D2. |
| E3 | **Prompt-swap** (§3.5): same texts × 4 prompt conditions + null-lang, per-phone + cell readouts. | H5. | Prompt moves realisation > text features → I4/I5 before new anchor; else prompt is voice-only as hoped. |
| E4 | **Zero-shot languages** (DE/ES already have panels; add TR/KO/AM from clean pool where recogniser calibrated): G1 frozen, per-phone seen/unseen split, human spot-check. | G-lang today; profile triage. | Report I/Q/S/P four-verdicts per language (PLAN §9.4); fluent-wrong-phones (low PER, failed cells) = triage failure mode caught. Minutes each. |
| E5 | **Progressive vs sentence chunking latency** (Mynah, no training): phoneme talker fed LLM tokens progressively vs sentence-wise; measure time-to-first-audio + WER/caps on e2e dialogues. | Variant A talker streaming. | If first-audio drops ≥300 ms at equal WER/caps → adopt progressive as S2S default; else sentence chunking is load-bearing for Pocket prosody — record why. |

### Tier 2 — Small trainings (owner GO; ~1.5–5.5 GPU-h per block; only on Tier 0/1 branches)

| # | Block | Design (matched) | Supported if |
|---|---|---|---|
| E6 | **Union retrain control** (§3.6). | Union (7 + FR + KAB) retrain @8k and @11k vs anchor+continuations, trimmed targets, 1 seed first then 2nd. | Retrain ≥ continuation on acquisition+retention+EOS → Track S pivots to retrains; else continuation economics vindicated. |
| E7 | **Norm-balanced I1 (+ control)** (§§3.1–3.2). PLAN §13.5 default: control + norm-balanced encoder + feature-group dropout, global guidance weight, interior hold-outs (`ɡ/b/d` masked). ~5.5 GPU-h. | Held-out joint (marked+identity, worst-neighbour) exceeds control by ≥0.15, CI excl. 0, no loss on trained phones; G-ctx read for every arm. Two seeds before adoption. Swap I6/I4 per E1/E3 branches. |
| E8 | **Feature-head ears** (§5.2 stage 1). Train schema-v3 head on frozen Nemotron (real speech, forced alignment gate ≤25 ms); controller GRU on features vs opaques (offline, then shadow-mode in Mynah traces). | Feature controller matches Tyger window AUC/latency on IT/EN/FR tracks and transfers thresholds with ≤-half the per-language tuning; shadow endpoints within ±1 frame of production on ≥90% turns. No serving switch until free-running duplex gate. |
| E9 | **Fast-loop continuers** (§5.4, Mynah only). Generated vs canned backchannels, A/B on demo dialogues + owner listening. | No increase in barge false-alarms / turn steals; owner prefers generated or ties; latency to backchannel < canned lookup + synthesis today. Revert is one flag. |

Explicitly *not* prioritised: another replay/LR/share titration (falsified family), coupled CFG sweeps (closed §23),
per-phone guidance tuning, Tamil acquisition (evaluator invalid), ES phoneme claims (instruments missing), VoiceChat
multilingual fine-tune, new anchor before E0–E3. Each has a named instrument/design blocker above; spending GPU-h
there first would measure the blocker, not the model.

## 7. Risks, limits, and what was not verified

- **This report ran nothing.** Every number is as recorded in the checkouts; worker artefacts, audio and weights were
  not opened (they live on DGX machines per AGENTS.md). Where STATE/FINDINGS mark a readout PROVISIONAL, I keep that
  label. Instrument validity (probes, recognisers, energy-based bounds) is the largest single uncertainty — several
  "model" failures in the history were evaluator failures (M2 alignment verdict INVALID; Tamil blind recogniser;
  defective replay rows), and the same may hold for open cells cited here.
- **Ledger not rebuilt.** Session-start step 3 (rebuild `build_ledger.py`, expect "ledger consistent") was not run
  because this was a read-only investigation that must not modify the checkout; ledger IDs (NDR-01, D12-10/16, OWN-14/32)
  are cited as written in FINDINGS/PLAN. A write session should rebuild before acting on §6.
- **Mynah reading is code+docs, not operation.** I did not run `make hybrid-multi`, e2e tests, or load tests; latencies
  and VRAM are as documented for the authors' machines (unified-memory caveats noted there). The `.work/` lab area and
  `frankenstein/` v1 design were skimmed, not audited. STIT was read only via UPB/Mynah references and pins, not as a
  separate checkout deep-dive.
- **Literature is search-grade, not systematic review.** CALM/drifting, Moshi/Hibiki, Freeze-Omni, Allophant/SPARC,
  VAP and continual-learning citations orient the design space; effect sizes were not meta-analysed, and 2026 preprints
  (e.g. articulatory-feature classification) are unreplicated. No claim in §§3–5 *depends* on a literature effect size —
  each has a local discriminator — by design.
- **Scientific risks of my proposals.** H1 (partial-specification training) is the highest-variance bet: it changes the
  optimum, so it can also *hurt* seen-language quality if group dropout is too aggressive — E7 must gate on trained
  phones, not only held-out. The phonetic bottleneck (§5.2) risks tone/quantity/prosody loss that only shows up in
  languages UPB cannot yet measure (yo tone, quantity contrasts) — prototype languages must include one tonal and one
  quantity language with *pre-calibrated* cells, or the prototype proves nothing about universality. Variant B's
  single trunk risks the classic duplex failure Mynah already documented for audio-only training (timing without
  content, caramel-1 0/18) if the LLM bridge is weak. All S2S variants inherit the no-AEC assumption; real-room barge-in
  remains untested in both projects.
- **What would change my mind.** (i) E1 graded+specific on fast pairs → D1 demoted, invest in data/time only. (ii) E0a
  codec collapse on stops → core-lane composition reframed as codec/frame-rate research (higher-rate or phase-aware
  latents), not encoder research. (iii) E6 continuation ≫ retrain → sequential acquisition is real economics, fund
  distillation/preconditioning. (iv) E0e feature controller ≪ opaque → keep Tyger as-is, limit features to evaluation.
  Each outcome narrows the mechanism, not the §0 goal — per the owner's rule, only the owner retires the goal.

## 8. References

### Repository sources (primary)

UPB: [AGENTS.md](/Users/gabrielemastrapasqua/source/personal/upb/AGENTS.md) ·
[PLAN.md](/Users/gabrielemastrapasqua/source/personal/upb/PLAN.md) (§0, §§6–13 esp. §13.0–13.17) ·
[STATE.md](/Users/gabrielemastrapasqua/source/personal/upb/STATE.md) (takeover, Gate-0, B1/B2-B/B3/§28, nights 1–3) ·
[FINDINGS.md](/Users/gabrielemastrapasqua/source/personal/upb/FINDINGS.md) ·
[objectives.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/objectives.md) ·
[architecture.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/architecture.md) ·
[encoder.py](/Users/gabrielemastrapasqua/source/personal/upb/upbn/encoder.py) ·
[schema_v3.py](/Users/gabrielemastrapasqua/source/personal/upb/upbn/schema_v3.py) ·
[train.py](/Users/gabrielemastrapasqua/source/personal/upb/upbn/train.py) ·
[acquire3.py](/Users/gabrielemastrapasqua/source/personal/upb/upbn/acquire3.py) ·
[objective3.py](/Users/gabrielemastrapasqua/source/personal/upb/upbn/objective3.py) ·
[SUPERVISED_TRACK.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/SUPERVISED_TRACK.md) ·
[NEXT_CYCLE.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/NEXT_CYCLE.md) ·
[EOS_PLAYBOOK.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/EOS_PLAYBOOK.md) ·
[ACQUISITION_PLAYBOOK.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/ACQUISITION_PLAYBOOK.md) ·
[IDEA_INVENTORY.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/IDEA_INVENTORY.md) ·
[UPB_S2S_VISION.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/UPB_S2S_VISION.md) ·
[MODEL_CAPABILITY.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/MODEL_CAPABILITY.md) ·
[ECOSYSTEM.md](/Users/gabrielemastrapasqua/source/personal/upb/docs/ECOSYSTEM.md) ·
Night receipts: `reviews/20261216_night/RECEIPT.md`, `reviews/20261217_night2/RECEIPT.md`,
`reviews/20261217_night3/RECEIPT.md` (in-checkout paths).

Mynah-S2S (local `/Users/gabrielemastrapasqua/source/personal/mynah-s2s`):
[README.md](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/README.md) ·
[modes.md](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/docs/modes.md) ·
[hybrid-multi.md](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/docs/hybrid-multi.md) ·
[architecture.md](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/docs/architecture.md) ·
[benchmarks.md](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/docs/benchmarks.md) ·
[research-summary.md](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/docs/research-summary.md) ·
[DESIGN.md](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/hybrid/DESIGN.md) ·
[phoneme_tts README](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/labs/phoneme_tts/README.md) ·
[Pocket runtime own.py](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/hybrid/tts/pocket/own.py) ·
[phonemes frontend.py](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/hybrid/tts/phonemes/frontend.py) ·
[ears own.py](/Users/gabrielemastrapasqua/source/personal/mynah-s2s/hybrid/ears/own.py).

### Literature and model cards (consulted via search; verify before citing numbers externally)

- Rouard et al., *Continuous Audio Language Models* (CALM), ICLR 2026 / arXiv:2509.06926 — Pocket TTS method (LSD
  one-step head, Mimi 32-d @12.5 Hz). Kyutai blog, *Building a Pocket TTS with a drifting objective* (2026-09-28) —
  drifting matches LSD, no JVP. HF Transformers *Pocket TTS* doc — 100M/6-layer public config vs 24-layer foundation.
- NineNineSix, *Tyger* model card (`nineninesix/tyger`) + blog — Nemotron 3.5 ASR Streaming 0.6B frozen + 3×768 GRU
  (14M) on layer-15, 320 ms hops, 8 s window re-encode. NVIDIA *Nemotron 3.5 ASR* docs — cache-aware FastConformer-RNN-T
  (24L, 1024-d), chunk presets 80–1120 ms.
- Défossez et al., *Moshi: a speech-text foundation model for real-time dialogue*, arXiv:2410.00037 — parallel Mimi
  streams + inner monologue, 160 ms theoretical latency. Kyutai *Hibiki / Hibiki-Zero* — streaming S2ST at 2.7B.
- Wang et al., *Freeze-Omni*, arXiv:2411.00774 (ICML 2025) — frozen LLM + streaming speech adapters + chunk-wise state
  prediction for duplex.
- Glocker et al., *Allophant: Cross-lingual Phoneme Recognition with Articulatory Attributes*, Interspeech 2023 /
  arXiv:2306.04306 — compositional embeddings + attribute classifiers improve zero-shot phone recognition. *SPARC*
  (vocal-tract kinematics) — articulatory analysis/synthesis with speaker disentanglement. *Improving Zero-Shot
  Phonetic Classification through Language-Agnostic Articulatory Features*, arXiv:2607.23606 — continuous AF vectors
  beat discrete tokens for rare phones (preprint, unreplicated).
- Hsiao et al., *Analyzing Mitigation Strategies for Catastrophic Forgetting in Spoken Language Models*, Interspeech
  2025 / arXiv:2505.17496 — replay > merging > LoRA-scaling; TTS stage forgets most.
- Ekstedt & Skantze, *Voice Activity Projection* line incl. *How Much Does Prosody Help Turn-taking?*, arXiv:2209.05161
  — phonetic info dominates turn/backchannel prediction, F0 secondary. Levinson & Torreira (2015) on turn projection;
  Gravano & Hirschberg on turn-yielding cues — final lengthening, reduction absence, intonational boundaries.

*End of report. No code was modified in its production; `git status` should show only this new directory as the
investigation's footprint (plus pre-existing untracked review artefacts noted at session start).*
