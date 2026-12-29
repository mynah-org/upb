# EMA / continuation policies for short-horizon UPB acquisitions — alternatives
# design and cheapest matched LAN experiment (2026-12-29, Mac-only)

Status: **DESIGN ONLY.** Zero SSH/GPU this pass; no trainer code changed.
Exact diffs for later implementation are specified in §7 and applied by
nobody yet. Sequencing constraint honoured throughout: nothing here delays
Gate-0 (`reviews/20261229_c3/LAN_PLAN.md` Step 1) or H3 Stages 0–2 (Step 5).
The cheapest experiment (§5) folds into already-planned H3 Stage-1/Stage-2
generation slots; the only new GPU spend is gen-only reconstructions on
existing trajectories, plus a strictly contingent matched retrain.

## 0. Verified current semantics (code-read this pass)

### 0.1 The EMA object, and where it sits in the loop

- `upbn/train.py:176-177`: `ema_decay_at(step, decay) = min(decay,
  (1+step)/(10+step))` — a from-scratch warmup ramp, **not** a constant.
  The cap `decay` (default 0.999, `train.py:83`, `acquire3.py:150`) is only
  reached at step 8990 (computed §1).
- `upbn/train.py:319-328`: `EMA` clones live params into a float32 shadow
  at construction; `update(step)` does `shadow ← d·shadow + (1−d)·live`
  with `d = ema_decay_at(step, decay)`; `swap()` exchanges live/shadow.
- Both trainers construct it from the *trainable* set only:
  `named = {model.* requires_grad} ∪ {cpe.*}` (`train.py:525-526`,
  `acquire3.py:701-702`). Frozen tensors (e.g. the bypassed text embed,
  `train.py:516`) are never shadowed.
- Update site: after `opt.step()`, once per optimiser step
  (`acquire3.py:957-959`; `train.py:644-646`). The shadow is written into
  every checkpoint payload as `"ema"` (`acquire3.py:809`,
  `train.py:576`).

### 0.2 Fork vs resume — the two trainers differ (load-bearing)

`acquire3.py` (the current acquisition trainer) fresh fork:

- Live weights load from `weights_of(ck, parent_weights)` — `"ema"` by
  default, replacing trainable tensors with the parent's shadow
  (`acquire3.py:80,494-503,529`).
- The shadow is then **cloned from live** (already parent-EMA weights) at
  `EMA(named, …)` (`acquire3.py:704` → `train.py:322`).
- `step` restarts at 0 (`acquire3.py:706`); the first update is
  `ema.update(1)` with `d = 2/11 ≈ 0.182` — the ramp restarts from zero
  every fork. **No parent shadow restore, no step carry-over on a fork.**
- `--resume` is the only path that restores shadow + step + optimiser +
  RNG (`acquire3.py:708-726`, shadow at :725-726) and loads **raw** live
  weights (:529). A resumed run therefore continues the ramp at its
  global step; a forked run restarts it. This asymmetry is the whole
  §2.3 question.

`train.py` `--init-from` fork diverges in both halves:

- Live weights load **raw** (`model.load_state_dict(ck["model"])`,
  `train.py:474`), and the parent shadow **is** restored
  (`train.py:540-541`) — but `step` still restarts at 0, so the first
  update (`d≈0.182`) overwrites 82% of the restored shadow in one step.
  The restore is therefore nearly inert beyond step ~10. Nobody should
  cite `train.py` fork behaviour as evidence about `acquire3` forks.

### 0.3 EMA as delivery vs EMA as training-time regularizer — verdict

**Verified: EMA is delivery-only inside a run. It never feeds back into
training.** Evidence:

- `native_loss3` reads live parameters only; the update order per step is
  loss → backward → clip → `opt.step()` → `ema.update(step)`
  (`acquire3.py:914-959`). No term in the objective references the shadow.
- `acquire3.evaluate()` never swaps EMA in (`acquire3.py:826-836`).
  `train.py:evaluate()` swaps only to *measure* `dev_ema`/`host_ema` and
  swaps back before training continues (`train.py:596-600`) — logging,
  not feedback.
- The anchor teacher is a **separate frozen copy** loaded from the
  parent's `parent_weights` selection (`acquire3.py:600-625`), not the
  running shadow. Anchors are a training-time pull toward the parent
  (§6.3); EMA is not.

The training-effect of an EMA policy enters **only between runs**: the
next fork's initial live weights (`--parent-weights ema`, default), the
next fork's anchor teacher, the generation/export selection
(`--weights ema|raw`), and resume's shadow restore. Consequence that
drives §5: **for one fork, any alternative EMA delivery is an exact
deterministic function of the raw trajectory** (shadow recursion over
saved raw states) — alternatives can be reconstructed post-hoc from one
training run with zero retraining, and a matched retrain that changes
only the EMA recursion must reproduce the raw trajectory *bit-identically*
(pre-registered equality gate, §5.5).

### 0.4 Delivery selection today: generation yes, inference export no

- Generation: `scripts/eval_upb_native.py:81-82,477-488` accepts
  `--weights {raw,ema}` (default raw); `experiments/nc1/run.sh:22-25,38`
  routes `UPB_GEN_WEIGHTS=ema` ⇔ arm name `*-EMA`, raw otherwise, and
  every generation directory records which weights it used. **RAW
  delivery for evaluation already exists with no code change** (§2.6).
- Inference export: `tools/release/export_inference.py:35-37,46,55,59`
  **hardcodes EMA** — `model.safetensors` is built from `ck["ema"]`,
  metadata `"weights": "ema"`, no flag. RAW (or SWA, or dual-shadow)
  as a *shipped* artifact requires diff D4 (§7). Any LAN verdict of the
  form "ship raw" is therefore not executable by export until D4 lands.
- Parent selection for the next fork already supports both:
  `--parent-weights {raw,ema}` (`acquire3.py:80`), fail-closed if the
  parent has no EMA (:497-498).

### 0.5 C2 progress/ending heads are outside EMA (verified)

Heads are excluded from EMA and from the model state dict; they are saved
under their own payload key (`acquire3.py:679-680,692-699,815-816`) and
are not in `named` (:701-702). Therefore a `--weights ema` generation
pairs **EMA backbone/encoder with raw-at-save-step heads** — the heads
were trained on the raw trajectory's `z`, the backbone delivered is the
shadow. For the H3-L2 vehicle this is moot (weights 0, no heads); for any
A1-style vehicle the pairing must be preregistered (§6.1).

### 0.6 Checkpoint cadence and the retain hazard (reconstruction inputs)

- `acquire3.save_steps = parse(--save-every) ∪ {last_step}`
  (`acquire3.py:486`); default `"250,500,1000"` (:167). But
  `standalone/run_train.sh:41` forces `--save-every $STEPS
  --no-initial-save` when the entry passes no `--save-every` — **final-only
  checkpoints** for such arms.
- C2 arms A0/A1 explicitly passed `--save-every 250,500`
  (`reviews/20261229_night/stage0/build_c2arm_entries.py:24`): inputs
  `checkpoint_000250.pt` + `checkpoint_000500.pt` existed at train time.
  The pilot C0 entry is not committed in `stage0/`; its cadence is a
  **worker fact owed by H3 Stage-0 preflight P1** (`config.json`
  `save_every` field), not assumable Mac-only.
- `standalone/retain.py:44-47,66-76`: retain snapshots **only the final**
  checkpoint (raw+EMA+cpe, optimiser dropped) and, with `--remove-full`,
  **deletes every full checkpoint in the directory, intermediates
  included**. A retained arm therefore has no reconstructable sequence —
  only final raw + final ramped-EMA. Whether C0/A0/L2 have been retained
  is a worker listing owed at E0 (§5.1). **Ordering rule for L2: run
  reconstruction before any retain step, or copy the 100/250 raw
  checkpoints aside (hashed copies) first.** Full-checkpoint size is
  ~5–15 GB planning envelope (optimiser fp32 moments + fp32 shadow;
  STATE recovery note "15 GB per training"); verify by `ls -l` at E0
  against the 100 GB-free disk gate.

## 1. Retention arithmetic (computed this pass from `train.py:176-177`)

Shadow recursion per fork: `S_t = d_t·S_{t-1} + (1−d_t)·θ_t`, `S_0 =`
parent-delivered weights, `θ_t` raw at step `t`. Parent coefficient after
`N` steps `R_N = Π d_t`. "Displacement fraction" `f` = delivered − parent
displacement as a share of the full raw displacement, *under a linearised
trajectory* `θ_t = θ_p + (t/N)·Δ` (hypothesis device only, §3): per-step
weights `w_t = (1−d_t)·Π_{u>t} d_u`, `f = Σ w_t·t/N`. Effective window
`1/(1−d_N)`. All values recomputed Mac-side this pass; the ramp column
agrees with `PREPROCESS_AUDIT.md` P9 (audit errata §1 applies: these are
parent-retention facts, **untested** by raw-vs-EMA comparisons).

| Policy (one 500-step fork) | Parent coeff. R₅₀₀ | Displacement frac. f | Window @500 |
|---|---|---|---|
| Ramp fresh (current) | 1.7e-18 | 0.90 | ~57 steps |
| Constant 0.999 | 0.606 | 0.21 | 1000 steps |
| Constant 0.99 | 6.6e-3 | 0.80 | 100 steps |
| Ramp, step carried from 3000 | 0.250 (per fork) | ~0.5–0.6* | ~360 steps |
| SWA uniform {100,250,500} raw | 0 (by construction) | trajectory mean | — |
| RAW (step 500) | 0 | 1.00 | 1 step |

\* Carried-step f recomputed exactly at preregistration (script in §5.4);
band from window arithmetic, not a measurement. Ramp reference points:
R₁₀₀=2.2e-12, R₂₅₀=7.7e-16, R₁₀₀₀=3.4e-21; `d(500)=0.98235`,
`d(3000)=0.99701` (window 334) — so even the 3000-step parent
`D3A3000-EMA` is a ~334-step recent average, **never** a Kyutai-style
1000-step average; the 0.999 cap binds only from step 8990.

**Successive 500-step forks** (parent = previous delivery each time):

- Constant 0.999: ancestor coefficient `0.606^k` — gen-2 still carries
  37% gen-0 weights, gen-5 still 8%. Dilution and ancestor ghosting both
  compound; forgetting is slowed exactly as acquisition is slowed.
- Ramp fresh: `R≈0` every generation; each delivery is its own last
  ~57 steps. No cross-generation weight ghosting; no delivery-side
  retention at all (retention must come from replay + anchors).
- Ramp carried (Alt 3): cumulative retention from a step-3000 ancestor
  after k forks `= Π_{3001}^{3000+500k} d(s)`: k=1: 0.250, k=2: 0.075,
  k=3: 0.026, k=6: 0.0020. The window grows with lineage length and hits
  the 0.999 cap at global step 8990 (~12 further forks), after which Alt 3
  degenerates into Alt 2 with a 1000-step window — silently, unless the
  counter is surfaced in receipts.
- SWA/RAW: parent coefficient 0 by construction each generation (the raw
  trajectory itself carries parent influence through training, which is a
  *functional* retention the coefficient does not measure — §3).

## 2. Alternatives

Format per alternative: mechanism → retention at 500 (from §1) → failure
modes → implementation surface. Diff identifiers D1–D5 are §7.

### 2.1 Current UPB ramped EMA, fresh fork (baseline)

Mechanism: §0.2 acquire3 semantics. R₅₀₀≈1.7e-18, f≈0.90, window ~57.
Failure modes: (a) the delivered artifact is mislabelled by habit — "EMA"
in every short-fork readout since the ramp means "last ~57 raw steps
smoothed", not a long average; cross-study comparisons of "EMA vs EMA"
(parent 3000-step vs fork 500-step) compare different objects (P9).
(b) Variance: no smoothing beyond ~57 steps, so battery volatility from
single raw tails passes through almost unattenuated (the H3 Stage-1
volatility probe exists precisely for this). (c) Repeated fresh-fork
warmup transients (Adam restart + 100-step LR warmup each fork) are
excluded from the delivered window only because the window is short —
a fragile accident, not a design property.
Surface: none (status quo). This is the control every other arm is
matched against.

### 2.2 Upstream fixed decay 0.999 (Kyutai-style)

Mechanism: `d_t ≡ 0.999` (verified upstream:
`training/checkpointing.py:29-38` constant-decay update;
`training/args.py:207` default 0.999; `init_from_use_ema=True`
`args.py:235` — read from the pinned clone this pass, carried values
agree with `PREPROCESS_AUDIT.md`). R₅₀₀=0.606, f≈0.21, window 1000.
Failure modes: (a) **acquisition dilution** — new phonetic capability is
delivered at ~1/5 linearised strength; a thresholded probe can read a
real acquisition as absent (false-negative promotion verdict, the mirror
image of Alt 1's variance risk). (b) Ancestor ghosting across successive
forks (§1). (c) At 100 steps R=0.905 — for the shortest forks (the
100–500-step range in the objective) delivery is ~91% parent; the fork
is nearly a no-op *as delivered* even though raw moved.
Surface: **not reachable by any existing flag.** `--ema-decay` is the
ramp *cap*: `--ema-decay 0.99` still starts at d≈0.18 and erases the
parent inside ~90 steps. Requires diff **D1** (`--ema-mode const`).
Reconstruction from saved raws: exact only with per-step raws (§5.3);
sparse-saved approximation is a different, labelled estimator.

### 2.3 EMA state preservation across acquisitions (carry step + shadow)

Mechanism: fork restores parent shadow (acquire3 fork already clones it
iff parent-weights=ema, since live starts there) **and** offsets the
step counter by the parent's step, so `d_t` continues up the ramp
instead of restarting. Resume already does exactly this (§0.2); Alt 3
extends resume semantics to forks. From a step-3000 parent: per-fork
R≈0.250, window ~360 growing to the 8990 cap. Failure modes: (a) the
counter becomes lineage-global — mixed `train.py`/`acquire3` ancestry,
snapshots, and derived checkpoints need an explicit `ema_step` payload
field or the offset is unrecoverable (checkpoint `step` is per-run).
(b) Silent regime change at the cap (§1): generation ~12 starts
delivering 1000-step averages with no receipt change unless `ema_step`
is recorded. (c) A fork that *changes task* (new donor language) inherits
a long window tuned for the old task's step count — the window answers
"how many steps has this lineage run", never "how much do I trust the
recent trajectory".
Surface: diff **D2** (offset + `ema_step`, resume/fork locked rules).
Cheaper variant worth naming: carry a *fixed offset floor* (e.g. start
ramp at step 500 ⇒ d₀=501/510) — one constant, no lineage state. It is
Alt 2 with d≈0.982→0.999 creep; listed so the preregistration can reject
it explicitly rather than reinvent it mid-experiment.

### 2.4 Dual EMA (short 0.99 + long 0.999), delivered selectably

Mechanism: two shadows updated per step; delivery picks one.
Short: R₅₀₀=6.6e-3, f≈0.80, window 100. Long: as Alt 2. The pair
brackets Alt 1 (f≈0.90) and Alt 2 (f≈0.21) and makes the
acquisition-vs-retention trade-off a *delivery-time choice* instead of a
training-time commitment — the only alternative that serves both Track S
promotion (deliver short, measure acquisition undiluted) and rollback
(deliver long, measure retention) from one trajectory.
Failure modes: (a) selection-after-results temptation — the delivered
shadow must be preregistered per claim, or dual EMA becomes a
garden of forking paths (pick whichever shadow passes). (b) Next-fork
parentage ambiguity: which shadow parents generation k+1, and does the
other shadow carry? Each choice is a different successive-acquisition
policy; §5.6 designs the two-generation test that decides it.
(c) `--weights`/`--parent-weights` enums, clone-guard bundle identity,
and the inference exporter all need the new shadow names.
Surface: diff **D3** (second shadow + payload keys + selection enums)
+ D4 for export. Generation-side selection is free via the
derived-checkpoint route (§5.3): write either shadow into `"ema"` of a
derived file, no trainer change needed for *evaluation*.

### 2.5 Post-training checkpoint averaging (SWA-like, no trainer EMA)

Mechanism: deliver a uniform (or tail) mean of saved raw states,
e.g. `θ̄ = (θ₁₀₀+θ₂₅₀+θ₅₀₀)/3` or `(θ₂₅₀+θ₅₀₀)/2`. Parent coefficient 0
unless the parent state is included in the mean (then 1/4 or 1/2 —
a *chosen* retention knob, unlike EMA's implicit one). This is Polyak
averaging over sparse saves; along a single trajectory the iterates are
in one basin by construction, so the usual weight-averaging caveat
(barriers between independently trained solutions) does not bite.
Failure modes: (a) uniform averaging includes the step-100 state, which
sits at the end of the 100-step LR warmup (`acquire3.py:147` default;
`lr_factor` reaches peak at warmup) — its transient pollutes the mean;
tail averaging {250,500} avoids this at the cost of less variance
reduction. (b) Sparse saves (3 points) capture almost none of the
per-step variance EMA smooths; SWA here is a *trajectory-position*
choice (mid-trajectory delivery), not a smoothing method — endpoints
must be read that way. (c) Depends entirely on save cadence surviving
(§0.6): an arm trained final-only has nothing to average.
Surface: **no trainer change.** Needs save cadence at queue time +
derive script **D5** (CPU, modelled on `tools/release/export_inference.py`
and the existing `run.sh merge|chimera` derived-checkpoint precedent,
`experiments/nc1/run.sh:64-69`) + the retain-ordering rule (§0.6).

### 2.6 RAW delivery as diagnostic control

Mechanism: deliver `θ₅₀₀`. R=0, f=1.00 by definition.
**Already possible for generation** (`--weights raw` default;
`run.sh preserve` without `UPB_GEN_WEIGHTS`, arm name *not* ending
`-EMA` — §0.4). **Not possible for inference export** until D4.
Failure modes: maximal tail variance (one optimiser step's noise is
the artifact); as a *production* policy it forfeits all smoothing.
As a *diagnostic* it is indispensable: it is the only arm that measures
the trajectory endpoint every EMA variant is a function of, and the
H3 Stage-1 `A0-raw` probe already queues it. Errata discipline
(`PREPROCESS_AUDIT.md` errata §1): `raw ≈ ramped-EMA` is *expected*
(f 1.00 vs 0.90, same recent window) and says nothing about Alt 2/3/4
retention; `raw ≠ ramped-EMA` measures variance/regime instability.
Either outcome leaves parent-retention **UNTESTED** until a
constant-decay (or carried-step) delivery is generated.
Surface: none for evaluation; D4 for shipping.

## 3. Delivery effect vs training effect, and the dilution hypothesis

Because the shadow never feeds back (§0.3), an EMA policy has two
separable effects that past readouts conflate:

1. **Delivery effect (within one fork):** which point/average of the
   *same* raw trajectory ships. Testable at gen-only cost by
   reconstruction (§5); differences here cannot be training effects.
2. **Training effect (between forks):** the delivered weights become
   the next fork's initial live weights and anchor teacher, so delivery
   policy shapes every subsequent trajectory. Testable only with a
   two-generation chain (§5.6); no single-fork readout speaks to it.

**Dilution hypothesis (H-dilute, hypothesis class — retention≈parent
weight intuition only):** a long-window delivery (Alt 2, R₅₀₀=0.606;
Alt 3 from a mature parent, R≈0.25/fork) preserves old capability in
proportion to its parent coefficient but dilutes a *newly acquired*
phonetic contrast in proportion to `1−f` (linearised: Alt 2 delivers
~21% of the raw displacement toward the new capability). At 500 steps
the predicted ordering of delivered new-capability strength is
RAW (1.00) > ramp ≈ SWA-tail > const-0.99 (0.80) > carried-ramp >
const-0.999 (0.21), with parent-language retention ordered *inversely*.
The intuition is deliberately crude — weight-space coefficients are not
functional strengths (a contrast can saturate nonlinearly well below
f=0.21, or fail to appear until f≈1) — which is why the falsifier is a
probe measurement, not the arithmetic:

- **Falsifier F-dilute:** on one calibrated phonetic cell (target recall
  + twin false alarm, §5.4), const-0.999 delivery recall within ±5pp
  (TOST) of ramped delivery ⇒ dilution negligible at this dose;
  recall ≤ ramped − 15pp with CI excluding 0 ⇒ dilution confirmed for
  the tested form. Intermediate = reported partial, never promoted.
- **Falsifier F-retain (symmetric):** parent-language retention slice
  (preserve battery, §5.4) improves ≤2pp under const-0.999 while
  acquisition drops ≥15pp ⇒ long window buys nothing here; the
  retention must be bought with replay/anchors instead.
- **Cell availability honesty:** the preserve panel yields **no
  calibrated Kabyle cells** (`PILOT_RECEIPT.md`: probe cells empty);
  r9 identity rules are calibrated for specific contrasts
  (`FINDINGS.md`: q|k calibrated; ħ:h not testable). H-dilute is
  therefore **UNTESTED on the L2 piggyback vehicle** (Arabic
  continuation, no calibrated emphatic cell — LAN_PLAN Step 9 census
  owns that gap) and is preregistered here against the first
  census-ready acquisition fork. On L2, only the retention/trail side
  (F-retain + battery endpoints) is measurable. Claiming a phonetic
  dilution verdict from L2 alone would violate AGENTS rule 2/5.

## 4. Interaction notes (binding on the LAN design)

### 4.1 C2 heads and C3-min: which delivery does the controller read?

C3-min reads progress/ending heads over `z` (`LAN_PLAN.md` Steps 2–3;
heads trained in C2 arms on the raw trajectory). Delivery choice
changes `z` (backbone weights) while heads stay raw-at-500 (§0.5) — a
pairing never trained together. Rules: (a) Gate-0 and offline replay
(Steps 1–2) proceed on existing captures regardless; they calibrate
thresholds for the *capture* delivery (A1 ramped-EMA + raw heads).
(b) If §5 changes the recommended delivery for head-carrying arms,
τ_done/K/hangover must be recalibrated on captures from the new
delivery before Step 4 locks thresholds — add that as a Step-4
precondition, not a Gate-0 delay. (c) For reconstructed arms on
head-carrying vehicles, average the heads over the same saves as the
backbone (heads are saved per checkpoint, `acquire3.py:815-816`) and
suffix the arm name to record the pairing; never silently reuse raw
heads on an averaged backbone. (d) The L2 vehicle (no heads) is
immune to all of this — another reason it is the right piggyback.

### 4.2 Anchors and replay already buy retention at training time

Anchor velocity/EOS terms pin the student to the frozen parent teacher
on replay rows (`acquire3.py:600-625,920`); replay rows are 75% of draws
at donor_share 0.25. Alt 2 delivery then adds a *second*, delivery-time
parent pull on top. In matched retrain arms (§5.5) anchors stay
byte-identical, so EMA-arm differences remain delivery-only — but the
*interpretation* must not credit EMA for retention the anchors already
provide. The two-generation design (§5.6) is where anchor×delivery
interaction (teacher = delivered parent) becomes measurable.

### 4.3 Trainer revision and review gating

Reconstruction (§5.3) needs **no trainer revision** (derive script +
generation entries on the current deployed revision). Alt 2/3/4
retrains need D1–D3, which must bundle into the r12 registration
(`LAN_PLAN.md` Step 0) with independent review of the actual diff
(REVIEW_POLICY) — they do not get their own fast-track revision, and
no EMA retrain queues before r12's review covers the EMA diff.
`--ema-mode`/`ema_step` join `RESUME_LOCKED` (`acquire3.py:66-74`)
from day one; a resume that silently re-ramps would invalidate §0.2.

### 4.4 Naming and clone-guard routing for gen-only arms

`run.sh` forces EMA generations into `*-EMA` arm dirs (§0.4). Derived
checkpoints fed via `"ema"` must therefore use names like
`L2SWA-EMA`, `L2C999-EMA`, `L2BLEND-EMA` — the suffix is routing, the
`results.json`/`EXPORT`-style provenance in the derived file (D5)
records the true method. Raw arms use non-`-EMA` names. Any mismatch
fails closed in `run.sh:38`, which is the desired behaviour.

## 5. Cheapest matched LAN experiment (dependency-ordered)

Ordering invariant: **E0/E1 fold into H3 Stage 0/1, E2 folds into H3
Stage 2 (L2 train), the matched retrain (§5.5) is contingent fallback.**
Gate-0,
H3 Stages 0–2, and M1 v2 sequencing are untouched; EMA work consumes
only gen-only slots on trajectories already being trained for H3.
Costs use the established precedent: 500-step train ≈0.25–0.3 GPU-h,
preserve-battery generation ≈0.15–0.3 GPU-h/arm (`run.sh:72` estimate
0.15, battery entries carry 0.3 envelope; LAN_PLAN §header
0.3–0.5/arm-chain). Re-measure at queue time; budget guard rules apply.

### 5.1 E0 — reconstruction-input inventory (0 GPU-h, CPU/worker read-only)

Fused with H3 Stage-0 preflight P1. On the worker, for C0, A0, and
(later) L2 run dirs: list `checkpoint_*.pt` + `snapshot_*.pt` +
`retention.json` presence and sizes; read each `config.json`
(`save_every`, `ema_decay`, `parent`, seed). Outcomes:

- Intermediates present (250 for A0/C0; 100/250/500 for L2) ⇒ E2
  reconstruction READY on that vehicle.
- Retained (snapshot-only) ⇒ reconstruction on that vehicle BLOCKED;
  final raw + ramped-EMA only ⇒ E1 (RAW probe) still READY.
- Never retained and intermediates never saved (final-only cadence,
  §0.6) ⇒ same as retained for E2 purposes.

E0 also verifies disk headroom for derived files (§5.3 storage) and
hashes every input checkpoint (clone-guard identity for gen entries).

### 5.2 E1 — RAW generation probe (gen-only, folds into H3 Stage 1)

Already LAN_PLAN Stage-1 scope (`A0-raw` volatility probe); this design
adds the EMA reading, not new work: generate A0 (and C0 in the same
slot if Stage-1's volatility trigger fires) with `--weights raw` on
the identical preserve panel/seeds/bundle as the existing EMA batteries.
Cost ~0.15–0.3 GPU-h per vehicle. Interpretation fixed in advance
(errata §1): raw≈ramped-EMA ⇒ variance small, retention still UNTESTED;
raw≪EMA ⇒ trajectory unstable in its last ~57 steps, multi-point saves
+ 2nd seed everywhere (Stage-1 rule). E1 must not be reported as an
Alt-2 test under any outcome.

### 5.3 E2 — sparse reconstruction on the L2 trajectory (gen-only piggyback)

Vehicle: H3 Stage-2 `L2` (P_filt pool, D3A3000-EMA parent, r11, seed 23,
500 steps — LAN_PLAN Step 5 Stage 2 already specifies checkpoints at
100/250/500 + raw + EMA). **Prerequisite added by this design: the L2
entry must not run retain `--remove-full` until E2 derivation is done**
(§0.6), and must use one pinned generation bundle rev shared by all E2
arms (Factor-6 hygiene). No heads on L2 ⇒ no head-pairing confound.

Derived deliveries (each written by D5 as a new snapshot-style derived
checkpoint: copied payload with `model`/`cpe` replaced by the delivered
tensors, `ema` set to the same tensors so `--weights ema` selects them,
optimiser dropped, provenance block with source sha256s + exact formula;
heads averaged identically if ever present):

| Arm (gen name) | Delivered tensors | Formula |
|---|---|---|
| `L2-EMA` (exists) | stored ramped shadow @500 | (status quo control) |
| `L2` raw (exists via E1 form) | raw @500 | θ₅₀₀ |
| `L2SWA-EMA` | uniform mean | (θ₁₀₀+θ₂₅₀+θ₅₀₀)/3 |
| `L2TAIL-EMA` | tail mean | (θ₂₅₀+θ₅₀₀)/2 |
| `L2C999-EMA` | sparse const-0.999 replay | recursion below |
| `L2BLEND-EMA` | parent chord blend | 0.214·θ₅₀₀ + 0.786·θ_parent |

Sparse const-0.999 replay (hold-last-value quadrature — **labelled
approximation, not equivalence**): `S₀ = θ_parent` (parent-EMA weights,
the fork's live start); for saves at steps t₁<t₂<t₃=500 with
`Δk = t_k − t_{k−1}` (t₀=0): `S_k = d^Δk · S_{k−1} + (1−d^Δk)·θ_{t_k}`,
`d=0.999`. Parent coefficient is exactly `0.999^500=0.606`; all other
weights are quadrature approximations of the per-step recursion.
`L2BLEND` matches Alt-2's linearised displacement fraction (f=0.214,
§1) with zero trajectory averaging — the dilution-vs-averaging
discriminator: if BLEND ≈ C999 on every endpoint, delivery effects are
pure chord dilution; if C999 ≫ BLEND on retention/trails, trajectory
averaging itself contributes (curvature/variance), and only per-step
retrain (§5.5) can size it exactly.

What reconstruction can/cannot prove:

- **Can:** delivery effects at sparse resolution on one real trajectory
  (SWA/tail exactly; blend exactly; const-EMA to quadrature error);
  RAW-vs-ramped (exact); ordering of f-values against battery endpoints.
- **Cannot:** per-step const-EMA equivalence (needs every θ_t);
  step-counter semantics of Alt 3 (no counter exists in saved files —
  `ema_step` is D2-new); training-effect of any policy (§3 effect 2);
  phonetic dilution on L2 (no calibrated cell, §3).
- **Storage:** one snapshot-style derived file per arm ≈ half a full
  checkpoint (no optimiser; planning envelope ~3–8 GB — verify at E0).
  Four derived arms ≈ 12–32 GB; intermediate raws stay untouched.
  Generation cost: 4 arms × ~0.3 GPU-h ≈ **1.2 GPU-h** (SWA, TAIL, C999,
  BLEND), runnable after L2's own battery, inside no critical path.
  A0 vehicle (if E0 finds its 250 checkpoint): SWA degenerates to TAIL
  {250,500} — run TAIL+C999+BLEND only (~0.9 GPU-h), strictly after
  H3 Stage-1 needs are met.

Preregistered decision rules (freeze before any E2 generation):

- If `C999 ≈ BLEND ≈ EMA` on trail>2s/caps (paired CIs include 0,
  TOST ±2pp) ⇒ delivery inert at sparse resolution for EOS/trails;
  Alt 2 question narrows to phonetic dilution on a future vehicle.
- If `C999` recovers ≥50% of the L2-vs-parent trail gap *less* than
  ramped EMA while BLEND tracks C999 ⇒ dilution is chord-like; Alt 2
  rejected for short forks on trail evidence alone.
- If `TAIL/SWA > EMA` on trails with CI excluding 0 ⇒ sparse averaging
  is a free variance win; adopt tail-save cadence (D5) for Stage-3 arms
  regardless of the EMA question.
- Any `dur_ratio<0.6` breach (+2pp, CI>0) rejects that delivery as a
  clean win (pilot guardrail convention).

### 5.4 Endpoints (all E1/E2 arms, identical machinery)

Primary (retention/trail side): paired trail>2s diff vs `L2-EMA` on
preserve panel_test8 (188 gens, seeds 11+29), item bootstrap 95% CI +
exact McNemar; secondary trail>5s, capped, trail p50/p90; per-language
always (yo/non-yo split mandatory per H3). Retention slice = the
parent-language subset of the same battery (same numbers, sliced —
no extra generations). Phonetic cell: **only** where a calibrated
contrast exists for the vehicle's donor (identity-probe rules with
real-speech calibration, AGENTS rule 2: target recall + twin false
alarm + alignment coverage + missing bounds; uncalibrated ⇒
INCONCLUSIVE, never a pass). On L2 this endpoint is declared
UNTESTED in advance (§3). The carried-step displacement fraction for
Alt 3 (R≈0.250/fork from step 3000) is recomputed by the §1 script at
preregistration freeze, not estimated here.

### 5.5 Fallback matched retrain (only if E2 fires or inputs missing)

Trigger: E2 shows a delivery effect ≥3pp trail>2s (CI excl. 0) between
any pair, **or** E0 finds no reconstructable vehicle. Arms: L2 recipe
byte-identical (parent, P_filt pool, seed 23, anchors, 500 steps,
saves 100/250/500) except `--ema-mode const` (D1) with
`--ema-decay 0.999` (Arm R999) and `0.99` (Arm R99, the Alt-4 short
shadow's training-time equivalent). Cost ≈0.55 GPU-h/arm end-to-end
(train 0.25–0.3 + preserve gen 0.3) ⇒ **≈1.1 GPU-h for both**; second
seed (+1.1) only on a borderline primary (point ≥3pp, CI includes 0).
**Equality gate (preregistered):** R999/R99 raw `checkpoint_000500`
tensors must equal L2's per-tensor (hashes recorded) — §0.3 guarantees
this if D1 touches only the decay; any mismatch stops the readout
until the diff is explained, because the arms would no longer be
delivery-matched. Alt-3 retrain (`--ema-carry-step`, D2) is a third
arm (+0.55) queued **only** if R999 shows a retention benefit worth
chasing with a lineage counter; its `ema_step` must read 3000 in
`config.json` or the arm is void. Alt-4 dual-shadow training (D3) is
**not** in the fallback: R99+R999 deliveries from two matched retrains
answer the same delivery questions at this scale; D3 is justified only
by a §5.6 successive-acquisition requirement.

### 5.6 Two-generation successive-acquisition test (design-only, later)

Question: delivery policy as *training* effect (§3 effect 2). Design:
from L2's trajectory derive `L2-EMA` and `L2C999-EMA` deliveries; fork
each for 500 steps on a second pool (the next authorised acquisition;
anchors on, teacher = respective delivery); read generation-1
capability retention + generation-2 acquisition on each lineage.
2 trains + 2×2 gens ≈ 1.2–1.6 GPU-h. This is the *only* design that
can decide Alt 3 vs Alt 4 parentage rules and the `0.606^k` ghosting
risk. Explicitly **not** in the cheapest LAN set; queued only after
the E2 readout + a census-ready second acquisition exists.

## 6. Readiness summary

| Element | Verdict | Condition / blocker |
|---|---|---|
| E0 inventory (fused H3 P1) | READY | worker read-only listing; 0 GPU-h |
| E1 RAW probe (fused H3 Stage 1) | READY | already in LAN_PLAN Stage 1 |
| E2 SWA/TAIL reconstruction | CONDITIONAL | E0 finds 100/250 raws; D5 script + review |
| E2 C999 sparse replay | CONDITIONAL | as SWA + quadrature labelled approximate |
| E2 BLEND control | CONDITIONAL | D5 (or existing `run.sh merge` chained) |
| E2 on A0 vehicle | CONDITIONAL | E0 finds A0 @250; else BLOCKED (retain) |
| Phonetic dilution endpoint | BLOCKED on cell | Step-9 census / calibrated contrast owed (§3) |
| R999/R99 matched retrain | CONDITIONAL | D1 in r12 + review; E2/E0 trigger (§5.5) |
| Alt-3 carried-step arm | CONDITIONAL | D2 in r12; only if R999 benefit (§5.5) |
| Alt-4 dual EMA in trainer | BLOCKED (deferred) | D3; unjustified until §5.6 need (§5.5) |
| RAW/SWA inference export | BLOCKED on D4 | exporter hardcodes EMA (§0.4) |
| Two-generation test (§5.6) | DESIGN-ONLY | needs 2nd acquisition + E2 readout |

Nothing above blocks Gate-0, H3 Stages 0–2, or M1 v2 B+E. The single
scheduling constraint exported to LAN_PLAN: **do not retain-delete the
L2 run dir before E2 derivation** (§0.6), and record `save_every` for
every LAN train arm in its receipt.

## 7. Exact diffs for later implementation (specified, NOT applied)

All trainer diffs bundle into r12 registration + independent review
(§4.3). Default behaviour of every flag must reproduce today's ramp
bit-identically (pure-test pinned), so r12 changes no existing arm's
trajectory.

**D1 — constant-decay mode (Alt 2; prerequisite for §5.5).**
`upbn/train.py`: `EMA.__init__(named, decay, mode="ramp")` storing
`mode`; `update(step)` uses `d = self.decay if mode=="const" else
ema_decay_at(step, self.decay)`. `upbn/acquire3.py`: add
`--ema-mode {ramp,const}` default `ramp`; pass through at :704; add
`"ema_mode"` to `RESUME_LOCKED` (:66-74); record in `config` (already
via `vars(a)`, :741). `train.py` mirror flag if `train.py` arms are ever
matched (same lock list :450). Tests: pure decay-sequence test
(const: shadow after 3 steps on toy scalars equals closed form;
ramp: unchanged golden values); resume-refusal test on mode mismatch.

**D2 — carried EMA step (Alt 3).** `acquire3.py`: add
`--ema-carry-step` (store_true); on fork, `ema_offset = int(ck["step"])`
if set else 0, and `ema.update(step + ema_offset)` at :959; on resume
offset is restored from payload, never re-derived from `--parent`.
Payload: add `"ema_step": step + ema_offset` in `save()` (:808-814);
record `ema_offset` + `ema_mode` in `RESUME_LOCKED`; `config` gains
`ema_step_at_fork`. Snapshot tool (`tools/storage/make_snapshot.py`)
must preserve the key (it copies non-tensor fields — verify, add to
its field test). `train.py` fork restore (:540-541) gets the same
offset treatment or an explicit refusal when combined — pick one,
test it; silence is the defect this diff exists to remove.

**D3 — dual shadow (Alt 4; deferred per §5.5).** `train.py:EMA` gains
optional second shadow (`decay_short`); payload keys `"ema"` (long,
back-compat) + `"ema_short"`; `weights_of` (`acquire3.py:494-503`) and
`eval_upb_native.py:81,479-487` enums gain `ema-short|ema-long`;
`run.sh` routing + clone-guard updated in the same commit or the arm
cannot be generated. Resume locks both decays + mode. Memory/step-cost
measured on a 6-step smoke before any gated use.

**D4 — selectable inference export (Alt 6/SWA shipping).**
`tools/release/export_inference.py`: add `--weights {ema,raw}`
(default `ema` = current behaviour, byte-identical output);
`EXPORT.json` `"weights"` (:59) and safetensors metadata (:46) record
the actual selection; the read-back equality proof (:48-50) compares
against the selected source tensors. `run.sh export-parity` unchanged
(still proves export == anchor EMA when ema selected).

**D5 — derived-checkpoint builder (E2; new file, no trainer change).**
New `tools/storage/derive_average.py` (CPU-only, worker via `cpu.sh`):
inputs = 1+ checkpoint paths + a weights spec (`--weights-spec` JSON:
per-source coefficients or `{"mode":"swa"|"tail"|"c999-sparse"|"blend",
"decay":0.999}`); output = new derived `.pt` + `.json` beside it.
Payload = snapshot-style copy of the highest-step source (model/cpe/
ema/cpe_config/config/parent/step/schema, optimiser `None`) with
delivered tensors in both `model`/`cpe` **and** `ema`; `progress_heads`
averaged over the same sources when present in all; provenance block
`{"derived": {"sources": [{path, sha256, step}...], "formula": <spec>,
"tool": sha256}}`. Refusals: mismatched `cpe_config`/shapes/dtypes
across sources, non-existent output, source = own output. Tests:
toy-tensor exactness for swa/tail/blend/c999-sparse closed forms;
refusal cases; derived file loads through `eval_upb_native --weights
ema` path on CPU smoke. (Interim alternative for BLEND only: existing
`run.sh merge` step, `P + λ((A−P)+(B−P))` with P=parent, A=raw500,
B=parent, λ=0.214 gives the same chord — D5 still required for
SWA/C999 and for provenance uniformity.)

## 8. NOT verified (explicit)

- Worker-side existence/size/retain state of C0/A0 intermediate
  checkpoints and C0's `save_every` — E0/P1 owed (§5.1). All cadence
  claims for C0 are conditional until then.
- Full-checkpoint and snapshot byte sizes (planning envelopes §0.6/§5.3
  only); derived-arm storage fits the 100 GB gate unverified.
- Upstream EMA update cadence beyond the class/args lines read this
  pass (`training/train.py` call sites not re-traced; carried from
  `PREPROCESS_AUDIT.md` §5.4).
- Alt-3 displacement fraction f band (~0.5–0.6, §1) is window
  arithmetic, not the exact §1-script value; frozen at preregistration.
- Whether snapshot payloads load through every generation path
  (snapshot preserves model/ema/cpe per its header; clone-guard +
  eval identity checks on a snapshot input are E0/E2 smoke items).
- GPU-memory/step cost of a dual shadow (D3) — no smoke run exists.
- Any phonetic-capability claim: H-dilute is a hypothesis with a
  stated falsifier and no calibrated cell on the L2 vehicle (§3).

*Ownership: this file only. No other files written; no SSH/GPU; no commit.
Trainer untouched; §7 diffs are specifications for a later implementer.*
