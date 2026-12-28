# EOS candidate mechanisms — induced temporal learning, not frozen monitors

Track A design audit, Mac-only, 2026-12-28. Companion to
`EOS_EVIDENCE_MAP.md` (all § references below are to that map unless
named otherwise). Status: **design only** — no implementation, no
training, no preregistration ratified. Every GPU-h figure is an anchored
estimate (±50%) from recorded costs (600-step continuations ≈0.4 GPU-h,
§13.33; INDUCTION_PREREG variants (b) 4–8 h / (c) 15–25 h; mirror
campaign anchors). Budget context at last guard read (2026-12-27T23:23Z):
230.23/380 GPU-h used — re-read on the worker before any spend; the 380
ceiling is owner-set and untouched by anything here.

## 0. Premise the designs must inherit

From the evidence map, five facts constrain every candidate:

1. **The frozen route is closed** (map rows 1–3, 5): no per-frame frozen
   readout lifts over the EOS tap in free-run states, and TF-trained
   signal does not transfer (G1/G2b/M1). Successors must *change the
   backbone's states during training* (Level II) and prove it
   free-running. TF-only evidence is inadmissible (G2b burden).
2. **There is no premature-truncation headroom** (row 16, oracles 0/18 +
   0/30). Designs aimed at "stop later to say the missing words" are
   aimed at a nonexistent defect. The live targets are: PV-style late
   stop / silent tail (inherited 0.42–0.47), pooled caps8 > 2%, babble/
   extra content, stop-time compression (stop ≈ 0.2·Tend + 0.5·Lsym —
   rate fidelity), and internal omission (unmeasured; report
   INCONCLUSIVE-capable until an instrument locks).
3. **The TF mechanism is content-plan × acoustic-end with a
   length×content interaction** (rows 18–19). Factorisation (D) mirrors
   it; scalar-progress designs (A) must explain why a scalar suffices
   where TF shows an interaction.
4. **Free-run failure is closed-loop** (r=0.16 TF/free calibration).
   Training regimes must include noisy history / rollouts, not only
   clean teacher forcing (`history_noise` exists in the trainer;
   rollout machinery does not — costed where needed).
5. **Both-seeds + battery-v2 content leg are the arbiter** (rows 15,
   21–22): paired Δ vs matched control, coverage + suppression
   subsample, caps8 pooled, silent-tail, babble transcript check,
   retention duals, PER guards, prompt-aware-clock baselines on every
   table. Traps: delays-but-babble, caps-down-omissions-up, clock
   masquerade, single-seed rescue (map §7).

Shared architecture facts (read in source for this audit):
Pocket-TTS backbone = causal transformer over a single prefix stream
(text/IPA prefilled once into KV; no per-step text token, no
cross-attention module); per generated frame the EOS tap is
`z = z_pre_eos` from `_backbone_z` (`out_norm(transformer(...))` gathered
at audio positions, optional `z_proj`); `out_eos(z)` gives the EOS logit;
training loss (`native_loss3`, `upbn/objective3.py`) = flow-matching +
EOS softplus-BCE on the shifted mask, with function-space anchors
(velocity/EOS/z) acting on **replay rows only**, conditioned pass
(velocity-null optional; EOS/z have no null pass). Frame clock 12.5 fps
(80 ms). Serving uses CFG=2 branches (conditional/unconditional rows) —
any per-frame state/head must define its branch semantics explicitly.
Mid-layer taps (L12/L20) are **not** materialised by the trainer today;
attaching there needs capture hooks (new machinery + review, costed in
C/A where relevant). Trainer loads checkpoints strictly by key set
(the `FixedLogVar` same-keys discipline) — any new module needs a
partial-load manifest + loader change, costed below.

Objective constraint (PLAN §0 / AGENTS.md): *no additional
inference-time modules*. Trained-in heads/state inside the model are
compatible; an external FSM/verifier that must run at serving is a
separate guarded-serving claim and must be reported as such (this
disambiguation decides candidate E's ranking).

## 1. Ranking

| Rank | Candidate | Serving change | Checkpoint compat | Falsification cost | Info / GPU-h |
|---|---|---|---|---|---|
| 1 | **D — Factorised linguistic × acoustic-end heads** | 2 in-model heads, zero-init | Continuation, any parent | ~2–3 GPU-h | **Highest** — tests free-run coupling of the measured TF joint mechanism |
| 2 | **A — Joint progress+on-track aux, backbone adaptation (Arm 1: heads dropped)** | None (Arm 1) | Best — standard format out | ~4 GPU-h (+ CPU words[] QA gate) | High — tests Level-II learnability itself |
| 3 | **C — Monotonic soft-alignment event supervision** | Optional cursor gate; supervision-only arm free | Continuation; label pipeline is the long pole | 0 (Stage-0) + ~2–3 GPU-h conditional | Medium — Stage-0 alone is high-info; full arm prerequisite-bound |
| 4 | **B — Recurrent temporal state inside the loop** | Stateful module, per-CFG-branch | Weak — serving-loop surgery | ~4–5 GPU-h | Medium — distinct mechanism, premise weakened by G1 |
| 5 | **E — NeuTTS-style native event tokens** | Alphabet change (+ optional FSM) | Poorest — new stream format | ~3–4 GPU-h (event-head-only first) | Low near-term, highest ceiling — stacked unknowns + objective tension |

Recommended sequence: CPU Stage-0 block (§7, 0 GPU-h) → D pair → A Arm 1
→ C full arm only if its Stage-0 passes. B/E deferred until D/A
mechanism legs report. Staged envelope to first decisive reads:
**≈6–10 GPU-h**.

## 2. Candidate D — factorised linguistic-completion × acoustic-ending (Rank 1)

**Mechanism.** Replace the single EOS logit with an explicit product of
the two factors TF already exhibits (map §6):
`logit_eos = c·logit_parent + a·logit_L + b·logit_A`, where
- `L_t = P(text exhausted | plan, generated history)` — linguistic
  completion, supervised from alignment coverage (`remaining==0`) on
  **generated** trajectories, plus zero-splice text negatives
  (TEXT_SUFFIX_SWAP / TARGET_MISMATCH / TEXT_EXTEND on untouched audio:
  L must stay low and must not advance — the exact gates frozen p̂ failed,
  map §2.6, now imposed on a *trained-in* head);
- `A_t = P(acoustic end | trailing-window acoustics)` — supervised from
  frames-since-speech-end (STIT speech_bounds on training/generated
  audio); internal pauses are A-negatives (A alone must not fire the
  stop — only L×A does), which is what makes the factorisation earn its
  keep over a scalar.
Init `a=b=0, c=1` reproduces the parent bit-exactly at step 0.

**Gradient path.** Flow loss (all rows) + EOS BCE through the combined
logit + aux BCE on L and A; gradients into both heads and the upper
backbone (scoped, e.g. L3-style layers 13–23 + heads first; widen only
on evidence) under always-on flow co-training. Aux gradient norm capped
at 5–10% of flow gradient norm (`INDUCTION_PREREG` (b) discipline).
Text-negative rows: flow loss **masked** (teaching plan→wrong-audio
mapping is the known poison; splice-artefact killer controls retained —
benign matched splices + natural room-tone/Mimi silence, never digital
zeros). Anchors unchanged (replay rows; donor rows unanchored by design
— census per map §3 contract).

**Params / latency (design estimates, NOT measured).** Two small heads
on z (L: linear/small MLP; A: linear on causal windowed-Z features
[Z_t, trailing mean/std — the residual screen's Zw construction,
recomputed in-loop]). <0.5M params total; two matmuls/frame at 12.5 fps,
negligible vs transformer + flow sampling. Branch semantics: heads
evaluate per CFG row; the serving stop decision must preregister which
combination drives it (conditional row, matching trace convention).

**Checkpoint compatibility.** Continuation from any current parent
(D3b@3000-R1 research candidate, TRIM25P-S23, D3A3000 lineage — exact
SHAs/bundles re-verified on worker). New keys → partial-load manifest +
loader change (one-time trainer cost, reviewed). Zero-init guarantees
no step-0 regression by construction (verify bit-exact GEN smoke).

**Streaming / causality.** Fully causal: per-frame heads on current z +
trailing windows only; no lookahead, no buffering beyond the A-head
window (≤9 frames = 720 ms trailing, already causal).

**Retention risk — MEDIUM.** Off-manifold text-negative rows and aux
pressure on upper layers are the risks; mitigations: grad cap, replay
anchors + census, retention duals as co-primary gates, both seeds,
speaking-rate-variance guard (no tempo flattening).

**Minimal falsification experiment (~2–3 GPU-h).** Matched pair, one
frozen parent: control = continuation, identical steps/data/LR, no
factorised heads; arm D = +heads with text negatives. 2 seeds × 600
steps (≈0.4 h each) + battery-subset GEN/eval (≈0.6–1.0 h) ≈ **2–3
GPU-h total (±50%)**. Pre-registered decision: PASS-path iff paired
Δ(late silent-tail rate + pooled caps8) improves with CI excluding 0,
**without** Δcontent-truncation worsening, babble/extra rising,
retention dual FAIL, or PER guard breach; mechanism legs: held-out
text-negative L-AUC ≥ 0.85, elapsed-matched, and A pause-specificity
(no fire-rate rise on pause-stress cells). Any leg failing closes D in
this form — cheaply, which is the point of ranking it first.

**Family falsifier.** If D's L-head, trained in with counterfactual
negatives, still cannot beat the prompt-aware clock on elapsed-matched
free-run pairs, factorisation on this backbone is dead and A/C inherit
the burden of showing what representation change would differ.

## 3. Candidate A — joint progress+on-track auxiliary supervision with backbone adaptation (Rank 2)

**Mechanism.** The redesigned H8 (map §4): two-channel aux supervision —
p̂ = fractional progress (syllable-nucleus-weighted word-interval
targets from `words[]` spans; Huber ±1 frame; flat in inter-word gaps;
**never** phone-interpolated inside words), m̂ = on-track/divergence
(counterfactual cells labelled off-track after divergence) — applied
to the backbone so the *representation* reorganises (Level II), not
merely read. **Arm 1 (first): heads dropped at export** — serving model
is architecturally identical to parent; all benefit must route through
backbone shaping into the existing EOS head. Arm 2 (only if Arm 1's
mechanism leg passes): zero-init residual gate from aux heads into the
EOS logit, kept at serving.

**Gradient path.** Aux losses (Huber on p̂, BCE on m̂) at z (L12 tap
optional — needs trainer hooks, deferred to Arm 2 consideration) →
heads + backbone scope (start upper layers; full-backbone variant (c)
only on evidence) with flow co-training mandatory (adapting upper
layers without flow misaligns them). History regime: `history_noise` +
matched noise on control (G2b lesson: clean-TF-only aux teaches
GT-history features that evaporate free-running; rollout-generated
states are the stronger form, machinery costed if Arm 1 with noise-only
is positive-but-weak). Aux grad cap 5–10%.

**Params / latency.** Arm 1: **zero** serving params/latency (heads
discarded). Arm 2: one small head + gate ≈ negligible. Training-only
costs dominate.

**Checkpoint compatibility.** Best of all candidates: Arm 1 output is a
standard-format checkpoint continuable/exportable exactly like today,
from any parent. Prerequisite is data, not surgery: `words[]` QA gate
(span vs `speech_bounds` ≤250 ms mismatch rejection, coverage audit).
Current status is **not training-ready**: gaps PT 3/196, EN 110/327
invalid unexplained (JOINT_SUPERVISION_DESIGN §4.1; §13.30 closed the
EN QA-script clipping bug, offset v3 217/327 valid — coverage still
incomplete). Gate: ≥80% verified pool before any training arm.

**Streaming / causality.** Arm 1: unchanged serving. Arm 2 heads causal
per-frame. Targets are offline (alignment) — allowed; serving never
sees them.

**Retention risk — MEDIUM-HIGH.** Deepest representation pressure per
step among A/C/D; progress targets can flatten tempo/prosody (rate-
variance + blind-listening guards mandatory, never TF R² alone —
`INDUCTION_PREREG` (b)). Replay census + anchors + duals + both-seeds
as in D, with a wider backbone scope to defend.

**Minimal falsification experiment (~4 GPU-h + CPU gate).** Gate first
(0 GPU-h): words[] coverage/QA on the chosen pool; abort A if <80%
verified. Then matched pair (same parent, steps, data, history-noise):
control vs Arm 1, 1000 steps × 2 seeds (≈0.7 h/arm-seed) + battery-
subset eval ≈ **4 GPU-h (±50%)**. Decision: mechanism leg FIRST —
elapsed-matched linear probe of remaining-content on the *new* model's
free-run dumps must beat clock/Z baselines (E6 form, GEN labels; G1's
0.835-with-zero-margin is the bar to clear *as representation*, i.e.
probe must lift over the new model's own EOS tap or the EOS behaviour
itself must improve). Behaviour leg as in D (late/caps/babble/retention
conjunctive). Preregistration must state the re-derived premise:
progress supervision is being tested against late/cap/compression
endpoints, **not** premature-truncation rescue (zero headroom, map §5).
Arm 2 gated on Arm 1 mechanism-positive.

**Family falsifier.** Arm 1 mechanism-negative (adapted backbone still
carries no elapsed-matched remaining signal beyond its EOS tap) closes
scalar-progress induction on this backbone at this scope; remaining
hope concentrates in C (path supervision) / B (state) / E (alphabet).

## 4. Candidate C — monotonic soft-alignment segment-event supervision (Rank 3)

**Mechanism.** Supervise a *path*, not a scalar: per-frame posterior
over target-unit cursor positions k=0..n (units = words or syllable
nuclei — see granularity below) trained with a forward DP loss
(stay/advance transitions, optional penalised skip, explicit silence
state) between an emission head on z and the target unit sequence;
a segment-event head predicts advance/stall/end. Two serving arms:
supervision-only (cursor dropped; backbone shaped) or gated (EOS
additionally requires cursor mass at the final unit — causal forward
filtering only, as in `proto/monotonic_tracker.py`).

**Gradient path.** DP forward–backward marginals differentiable into
(B1) emission scores `<W z_t, e(unit_k)>` (unit-embedding form — unit
count varies per utterance, so a fixed-Vocab softmax head does not
apply) + backbone; (B2) event BCE (advance/stall/end per frame).
Silence state absorbs pauses without advance pressure (pause-invariance
is structural, not hoped-for). This is the only candidate teaching
*order* explicitly; A/D teach *position*.

**Params / latency (estimates).** Emission projection + unit embeddings
<small (order 0.1–0.5M); serving forward filtering O(1)/frame
amortised (cursor distribution over ≤ n+1 positions, banded), negligible
at 12.5 fps. Offline forward–backward for training targets only.

**Checkpoint compatibility.** Continuation from any parent (new head
keys → partial-load manifest as in D; supervision-only arm exports
standard format). The binding prerequisite is labels: forced-alignment
unit spans at pool scale with QA (speech_bounds cross-check). Phone-
level units are **rejected at 12.5 fps**: ~1 frame/phone and phoneme-CTC
infeasible on 36–39% of rows in fast subsets (Duplex W319–W321 IT
census; UPB nuclei accounting: nuclei > frames = 0/9925, so nucleus/
word targets are representable without row filtering — never filter
fast rows, they are the rate tail).

**Streaming / causality.** Causal forward filtering is exact
(probability mass only moves forward; silence freezes).
The `proto/` tracker is the reference logic + test harness for the
gated arm, including its failure states (stall → SUSPECT, truncation →
never verifies).

**Retention risk — MEDIUM.** Alignment pressure is strong; tempo
flattening is the named risk (rate-variance guard). Emission-head
supervision could also pull z geometry — retention duals + anchors +
both-seeds apply. DP-skip penalties must be preregistered (free skip =
omission-blind; forbidden skip = brittle on alignment errors).

**Minimal falsification experiment (Stage-0 0 GPU-h, then ~2–3 GPU-h).**
Stage-0 (CPU, existing FREECAP captures): train the cursor emission on
GEN-domain captures (RT-trained prohibited, map §2.8), speaker-
disjoint; test elapsed-matched discrimination + truncation behaviour
(missing-final-unit streams must not verify — the soft-DP failure,
map row 8, is the bar: tracker AUC on TRUNC cells must exceed chance
with CI excluding 0.5, unlike likelihood-DP's 0.522). G1 predicts this
may fail — that is precisely why it costs 0 GPU-h. Only on Stage-0 pass:
matched 600-step × 2-seed pair as in D (≈2–3 GPU-h with bundle eval).

**Family falsifier.** Stage-0 fail (GEN-domain cursor unreadable beyond
clock/EOS tap, or truncation-blind like likelihood-DP) closes C's
serving form; C-supervision-only then survives only as an A-variant
(path-shaped aux) and must be re-preregistered as such.

## 5. Candidate B — lightweight recurrent temporal state inside generation (Rank 4)

**Mechanism.** Add a persistent causal state variable the transformer
must currently reconstruct from KV history each frame:
`s_t = GRU(s_{t-1}, [z_t; a_{t-1}])` (a = emitted latent embedding),
consumed by (Arm B1, first) a zero-init residual into the EOS logit
only, or (Arm B2) also as zero-init residual conditioning into the flow
path. Trained end-to-end (state in the training graph, unrolled over
training sequences with `history_noise`; the 375-frame serving cap
bounds the horizon favourably). Optional aux completion BCE on s_t.

**Gradient path.** BPTT through the recurrence into GRU + backbone
(upstream z) + EOS head; flow loss co-trained. Unlike A/C/D the
supervision can be *only* the ordinary flow+EOS losses — the state
earns its keep by making those losses easier — or aux-augmented. The
preregistration must pick one; aux-augmented B collapses toward A with
extra state, and the comparison must say so.

**Params / latency (estimates).** GRU h=256 over (d+32)-dim input:
order 0.3–0.8M params; per-frame O(h·(d+h)) at 12.5 fps — trivial vs
transformer+flow. The real cost is serving surgery: per-CFG-branch
states (conditional/unconditional rows evolve separately), reset/init
semantics (prefill has no frames → s_0 = learned init at first
generated frame; prompt-length independence must be tested), and
state checkpointing for streaming resume.

**Checkpoint compatibility.** Weak: new stateful module in the step
loop; partial-load manifest; every downstream continuation must carry
the state module (anchors do not cover it today — new anchor terms or
explicit exemption needed, with census). Parent behaviour at init is
preserved only via the zero-init residual (verify bit-exact smoke).

**Streaming / causality.** Causal by construction (the point of the
design). Named risks: state divergence OOD on long/degenerate
trajectories (cap-bounded), train/serve skew (TF unroll vs free-run —
mitigate with history noise first, rollouts if positive), branch-state
mixing bugs (guided combination must never average states).

**Retention risk — MEDIUM-HIGH.** Feedback path can destabilise flow
(zero-init + grad cap mitigate); state trained on parent languages may
not transport across acquisitions (replay must cycle the state; a
frozen-state acquisition arm is a required control).

**Minimal falsification experiment (~4–5 GPU-h).** Arm B1 matched pair
from one parent: control vs B1 (EOS-residual only, flow untouched),
1000 steps × 2 seeds + serving-loop smoke/review overhead ≈ **4–5
GPU-h**. Decision conjunctive as in D, PLUS the mechanism leg that
makes B falsifiable as *state* (not backbone drift): inference-time
state ablation (zero s_t mid-utterance / from start) must collapse the
improvement toward control; matched-param KV-only control (same steps,
wider EOS head, no state) must not reproduce it. If ablation does not
hurt, B is dead regardless of behaviour gain (gain = ordinary training
effect, claimed as such).

**Family falsifier / premise warning.** G1's result — per-frame EOS tap
already carries the free-run completion signal — predicts persistent
integration is *not* the missing variable for completion per se.
B's premise survives only for genuinely integrative quantities
(pause-duration accumulation, rate estimation over long spans). The
preregistration must name which quantity s_t is for, and its
elapsed-matched probe must beat clock+KV baselines on that quantity,
or B should not be queued.

## 6. Candidate E — NeuTTS-style event tokens learned natively (Rank 5)

**Mechanism.** Change the generation alphabet: interleaved stream of
acoustic FRAMEs (flow latents, as today) and symbolic events over
word/nucleus units on the 12.5 fps grid — START, DUR(k frames),
END, GAP-DUR, EOS — emitted by a linear event head on z, with event
embeddings fed back into the causal stream (the NeuTTS Mini 1 pattern,
`NEUTTS_AUDIT.md` Q3/Q4: 20 ms DUR grid, ≤100 per token, grammar-forced
slots; UPB variant quantises DUR in 80 ms frames, optionally ×4
sub-frame tokens if word-boundary precision ≤40 ms is ever required —
default: frames only). Training targets from an offline aligner built
natively (words[]/forced-alignment spans → timed event streams).

**Licence boundary (binding).** NeuTTS Mini 1 is under the NeuTTS Open
License 1.1 (commercial only below $1M revenue; condition extends to
outputs), **not** Apache-2.0 (`NEUTTS_AUDIT.md` Q6). Implementation must
be original UPB code from the audited *idea*; no NeuTTS code, weights,
tokenizer assets, or voice files. This candidate is ideas-only.

**Gradient path.** Event CE into backbone + event head + event
embeddings; flow loss on frames unchanged; EOS BCE replaced by (or
tied to) the EOS event. Discrete event sampling at serving branches
the step loop (event step vs frame step) — new serving code path.

**Params / latency (estimates).** Event head + embeddings for
~10–120 event classes: <1M params. Per-step cost unchanged in kind;
stream length grows by ~3 events/word (negligible frames).

**Checkpoint compatibility.** Poorest: existing checkpoints cannot emit
events (embeddings/head untrained); continuation must teach a new
alphabet on an old backbone (heads-only 600–1000 steps *may* suffice if
backbone features transfer — unproven, and it is the cheapest unknown
to retire first, below). Strict-load breaks; every future acquisition
must maintain timed-stream behaviour through replay (anchors do not
cover events; replay pools need timed rows).

**Streaming / causality.** Causal interleaved stream ✓. The intrinsic
tension: NeuTTS's structural guarantee ("EOS impossible before
done == n_units; END pinned to stated DUR; runaway past text-end
impossible") comes from an **external Grammar FSM** masking/Forcing
events at serving — an inference-time module, in direct tension with
PLAN §0's "no additional inference-time modules". Without the FSM,
events are self-declared intentions: symbolic validity ≠ acoustic
realisation (NeuTTS deepening; Duplex W236–242 TRUNC blindness; UPB
variant-(a) faithful-wrong-plan null, map §2.6) and the guarantee
evaporates. With the FSM, the claim is guarded serving, not backbone
universality, and must be reported under that name with its own gates.
Either horn must be chosen explicitly in preregistration; "event
tokens" alone claim neither.

**Retention risk — HIGH.** Alphabet competition with flow objectives;
timed-stream maintenance across all future acquisitions; aligner-label
quality becomes a permanent data-contract surface (cf. H1 label-hygiene
lessons, map §3).

**Minimal falsification experiment (~3–4 GPU-h, FSM-free first).**
Event-head-only continuation: train event embeddings+head (backbone
scoped upper layers) to emit timed streams on aligned pools, events
*logged, not acted on* (EOS/flow serving unchanged). Success bar
(pre-register): parse consistency violations ≈ 0 on held-out GEN
(fraction only), stated-END vs forced-alignment boundary error median
≤2 frames, DUR accuracy within ±1 frame on ≥90% units, both seeds,
600 steps from one strong parent + aligner-target build (CPU-heavy)
≈ **3–4 GPU-h**. If the backbone cannot learn to *state* durations
accurately, grammar gating is moot and E stops here. Only on pass does
the FSM-vs-objective question (§6 above) become decidable spend —
as a guarded-serving design under separate gates, never as a backbone
claim by default.

**Family falsifier.** Event-head-only fail closes native event tokens
on this backbone at this scope. Event-head pass + FSM refusal leaves
E as a *timing-reporting* feature (declared timings, NeuTTS-style
word times) — valuable, but not an EOS mechanism, and must not be
sold as one.

## 7. Shared Stage-0 block (0 GPU-h, do before any GPU spend)

Independent of ranking; each item sharpens a named premise above:
1. **Part A decomposition rerun** with the S69-04-fixed measurer
   (map §6): does the −13.9f PT free-run offset decompose into genuine
   terminal omissions vs silent-tail lag? Decides whether any
   architecture urgency claim is licensed at all.
2. **Strict coverage audit** (minimum-duration over
   `end_frame_by_phone` spans; map §5.3 caveat).
3. **G2a census**: PT→AR frozen transfer status + AR tap-form census
   (map §9) — closes the last frozen loose end on existing captures.
4. **words[] coverage/QA** for one concrete pool (A/C gate; ≥80%
   verified or those candidates do not queue).
5. **C Stage-0 cursor screen** on FREECAP captures (§4).
6. **GENmimi lag sweep** E2 Stage-0 (−5..+5 + span pooling; map §2.8
   conditional reading).

## 8. NOT verified

- All params/latency figures are parametric design estimates from
  module shapes, **not measured** on Pocket-TTS (hidden widths, flow
  step counts, and per-frame serving cost were not profiled in this
  Mac-only audit; the only measured serving-adjacent numbers cited are
  Duplex CPU smokes, cross-project).
- GPU-h estimates anchored to recorded costs (±50% per project
  convention); trainer/loader changes (partial-load manifests, L12/L20
  hooks, rollout machinery, serving-loop surgery for B/E) carry
  implementation+review time not counted in GPU-h. Independent review
  (`docs/REVIEW_POLICY.md`) is required before any candidate's results
  are authoritative — none of these designs has been reviewed.
- Checkpoint compatibility assumed lifecycle continuity (continuation
  from D3b@3000-R1 / TRIM25P / D3A3000 lineages); exact checkpoint
  SHAs, eval-bundle revisions, and symmetric worker deployment must be
  re-verified by hash at LAN (none checked here).
- words[] QA numbers are as recorded in §13.30/JOINT design; the
  per-pool audit (§7.4) has not been run by this audit.
- NeuTTS facts are from the 2026-12-23 source audit at revision
  4041ce56 (inference-code read; GGUF-gated values NOT-VERIFIED there);
  no NeuTTS code was run or reused here.
- The `proto/` tracker validates DP *logic* on synthetic posteriors
  only; emission quality on real Mimi latents (the §2.8 burden) is
  entirely unproven by it.