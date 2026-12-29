# EMA history — exact implementation and evolution (Mac-only archaeology)

**Date:** 2026-12-29. **Scope:** zero SSH/GPU; every claim is read from this
checkout at HEAD `6b1b55dc`, the upstream clone `/tmp/upb_upstream_main/repo`
@ `cf3c1807` (v4.0.2 trainer identity per `UPSTREAM2_AUDIT.md`), or `git
log/blame` on the local repo. Worker-side entries/configs/checkpoint payloads
not in the repo are marked **UNVERIFIABLE-Mac** explicitly.

**Relation to prior audits:** extends `../20261229_night/upstream2/UPSTREAM2_AUDIT.md`
§3.3 D10 ("EMA 0.999 both; UPB short continuations + fork-from-EMA vs eval-raw
conventions") and `../20261229_h3/PREPROCESS_AUDIT.md` P9/P10 without repeating
them. What is new here: (a) git-dated birth of the ramp and proof that no
predecessor in this repo had any EMA; (b) the exact init/restore asymmetry
between `train.py` forks and `acquire3.py` forks (P9 flagged it in one line;
§2.3 below proves reachability); (c) the step-index off-by-one; (d) the named
set, incl. the C2 progress heads; (e) per-recipe decay/horizon/steps/delivery
with receipt pointers; (f) corrections to P9's framing where the arithmetic
or the fork semantics differ.

**Evidence classes:** MEASURED-from-code = read in source this pass;
receipt-backed = number/command in a repo receipt/spec/registry, cited not
re-run; computed = arithmetic on code-verified constants (run this pass, Mac);
inferred = argued from the above, falsifier named; UNVERIFIABLE-Mac = needs a
worker.

## 0. Head findings

1. **The ramp `(1+step)/(10+step)` was born with EMA itself in UPB.**
   `ema_decay_at` and `class EMA` enter in one commit,
   `0e369e68` (2026-12-09, "Add UPB-native trainer revision 2 with conditional
   dropout and EMA") — the commit that creates `upbn/train.py` (MEASURED-from-code,
   `git log -S ema_decay_at` + `git blame`). There is no fixed-decay UPB
   predecessor to recover: the predecessor trainer
   `scripts/train_upb_native.py` (schema `/1`, commit `b704a677`) contains no
   EMA at all (grep: zero hits for `ema` outside `schema`), and the Mixed-era
   trainers contain none either (§4.2). The ramp's constants (10, cap at the
   configured decay) have never changed since `0e369e68` (blame: lines
   176–177, 319–336 all still `0e369e68`).
2. **Kyutai (both the foundation export and the current trainer) uses a
   constant decay, no ramp, no step argument** (`training/checkpointing.py:21-38`,
   `training/args.py:207`, `training/train.py:315-316` on `cf3c180`).
   UPB copied the class shape (clone `.float()`, `mul_/add_` update) and
   changed exactly one thing: the decay became step-dependent. That one
   change is load-bearing at UPB's horizons: the ramp reaches the configured
   0.999 only at step 8990, beyond every UPB run except the 8,000-step W2
   parents (where it reaches 0.99888).
3. **Fork semantics differ between the two UPB trainers, and both differ
   from a naive reading:**
   - `train.py --init-from` (fork): live weights = parent **raw**; shadow =
     parent **EMA** restored via the `elif` at `train.py:540-541`. Live and
     shadow start *different* by exactly the parent's raw−EMA gap.
   - `acquire3.py` fork (the current recipe): live weights = parent weights
     selected by `--parent-weights` (default `ema`); the shadow is cloned
     from those live weights at construction (`acquire3.py:701-704`) and is
     **never** restored from the parent checkpoint — the restore at
     `:725-726` sits inside `if a.resume:` and is unreachable on a fork.
     If `--parent-weights ema` (default), shadow₀ = parent EMA = live₀
     exactly. If `--parent-weights raw`, shadow₀ = parent raw.
   - `acquire.py` (rev2) behaves like `acquire3` (resume-only restore,
     `acquire.py:355-356`); its default `--parent-weights` is `raw`, not `ema`
     (`acquire.py:55`) — a default flip between rev2 and rev3 that matters for
     reading old entries.
4. **Off-by-one (MEASURED-from-code):** both loops do `step += 1` *before*
   `ema.update(step)` (`train.py:619,646`; `acquire3.py:906,959`), so the
   first update of any run uses step 1 → decay 2/11 ≈ 0.1818, not the
   `ema_decay_at(0)=0.1` the unit test asserts
   (`tests/test_upbn_encoder.py:328`). Step 0 is never fed. The practical
   difference is one step of an already-fast ramp; it is recorded here
   because any independent reimplementation keyed to the test would be
   off by one update.
5. **Resume is exact for EMA in both trainers:** optimizer, step, sampler,
   Python/CPU/CUDA RNG and the flow-loss generator are restored, and the
   shadow is overwritten from `ck["ema"]` (`train.py:530-539`,
   `acquire3.py:719-726`). Because the *step counter* resumes, the ramp
   continues from the resumed step — a resumed fork does not restart the
   ramp. (A *new fork* does: step resets to 0, optimizer is fresh.)
6. **The shadow covers `model.*` (backbone params with `requires_grad`) plus
   all of `cpe.*` (encoder params, no grad filter)** in both trainers
   (`train.py:525-526`, `acquire3.py:701-702`). Buffers (`emb_mean/emb_std`,
   fixed loss-weight) are never tracked. The C2 progress/ending heads are
   **not** in the shadow: they are plain `nn.Linear` objects in a local dict,
   never registered on `model`/`enc` and never added to `named`
   (`acquire3.py:679-699`, comment at `:679-680` verified against the code);
   they are checkpointed raw-only under `payload["progress_heads"]`
   (`:815-816`) and have no EMA counterpart anywhere. `train_access.py` tracks
   only `cpe.*` (encoder-only trainer, `:148`).
7. **Delivery is a per-evaluation choice, not a checkpoint property:**
   checkpoints always carry both raw (`model`/`cpe`) and shadow (`ema`)
   (`train.py:575-576`, `acquire3.py:808-809`). `--parent-weights ema` loads
   the shadow over the raw state (`acquire3.py:494-503`); battery/`eval`
   "EMA arms" evaluate `--weights ema` (`scripts/eval_upb_native.py:81,479-487`,
   default `raw`). Upstream exports the shadow into `model.safetensors`
   unconditionally when an EMA exists (`checkpointing.py:133-140`).

## 1. The exact current implementation (MEASURED-from-code)

### 1.1 The class and the schedule (`upbn/train.py:176-177,319-336`)

```python
def ema_decay_at(step: int, decay: float) -> float:
    return min(decay, (1.0 + step) / (10.0 + step))

class EMA:
    def __init__(self, named, decay):
        self.decay, self.named = decay, named
        self.shadow = {k: p.detach().clone().float() for k, p in named.items()}

    @torch.no_grad()
    def update(self, step: int) -> None:
        d = ema_decay_at(step, self.decay)
        for k, p in self.named.items():
            self.shadow[k].mul_(d).add_(p.detach().float(), alpha=1 - d)
```

- Shadow dtype is always float32 (`clone().float()`), regardless of param
  dtype; on load it is cast back per-tensor (`weights_of`, §1.4).
- `swap()` (train.py only, `:330-336`) exchanges live↔shadow in place for
  the dev-loss EMA readout (`evaluate`, `:596-600`); used by `acquire3`
  only indirectly — `acquire3.evaluate` never swaps (it evaluates raw only,
  `acquire3.py:826-836`, so acquire3 dev losses are raw-weight losses).
- `--ema-decay 0` disables EMA entirely (`ema is None`, checkpoints store
  `ema: None`); `--parent-weights ema` then hard-fails. Default decay is
  0.999 in all three trainers (`train.py:83`, `acquire3.py:150`,
  `acquire.py:93`, `train_access.py:58`).

### 1.2 Ramp arithmetic (computed this pass from the verified formula)

| step fed to `update` | decay `min(0.999,(1+s)/(10+s))` | effective window `1/(1−d)` |
|---|---|---|
| 1 (first update) | 0.1818 | 1.2 |
| 10 | 0.5500 | 2.2 |
| 100 | 0.9182 | 12.2 |
| 250 | 0.9615 | 26.0 |
| 500 | 0.9824 | 56.7 |
| 1000 | 0.9911 | 112.2 |
| 3000 | 0.9967 | 300.2 |
| 8000 | 0.9989 | 898.2 |
| 8990 | 0.9990 (cap reached) | 1000 |

Retention of the initial shadow after N updates `Π_{s=1..N} d(s)` (computed):
N=100 → 2.2e-12; N=250 → 7.7e-16; **N=500 → 1.7e-18**; N=1000 → 3.4e-21;
N=3000 → 1.8e-25. Constant-0.999 retention for contrast: 0.999^500 = 0.606,
0.999^3000 = 0.050. These reproduce P9's numbers exactly; the crossover
step (first s with `(1+s)/(10+s) ≥ 0.999`) is **8990** (computed; the test's
100000 probe only checks the cap, not where it binds).

Two readings of the same table, both needed below:

- *As a from-scratch warmup* (the design intent, inferred from the form):
  early in a long run the shadow tracks live weights almost immediately
  (window ~1–12 steps for s ≤ 100), so the random-init transient does not
  pollute the average. This is the standard "(1+t)/(10+t) debiasing" shape.
- *As a fork delivery*: after 500 fork steps the shadow is an average of
  roughly the last ~57 raw steps (window at s=500) with effectively zero
  parent content (1.7e-18). P9 stated this; the coordinator errata
  (`PREPROCESS_AUDIT.md` errata §1) correctly notes it is a *variance
  amplifier* between two ramped forks, not a mean-shift confound *between
  C0 and A0* (both are ramped). It remains a mean-shift confound between
  any ramped fork and its long-run parent (e.g. D3A3000-EMA vs A0-EMA),
  and against any constant-decay counterfactual — that comparison has
  never been run (P9 errata §1, still owed).

### 1.3 Initialization — clone of what, when (MEASURED-from-code)

`EMA.__init__` clones the *live parameters at construction*. What that is
depends entirely on construction order, which differs per trainer:

| Trainer / mode | Live weights at construction | Shadow₀ (before any restore) | Restore after construction |
|---|---|---|---|
| `train.py` fresh | Pretrained backbone (`make_model`, `start_from_pretrained=True`) + freshly built encoder | Clone of that init | none |
| `train.py --init-from` (fork) | Parent **raw** (`ck["model"]`, `:474`) | Clone of parent raw | **Yes:** `elif` `:540-541` overwrites shadow with `ck["ema"]` (parent EMA) |
| `train.py --resume` | Parent raw (same load path) | Clone of raw | **Yes:** inside resume block `:538-539`, shadow := `ck["ema"]` |
| `acquire3.py` fork | Parent weights per `--parent-weights` (`weights_of` applied before load, `:529-530`) | Clone of those (= parent EMA by default) | **No** — restore is inside `if a.resume:` (`:725-726`) only |
| `acquire3.py --resume` | **Raw** (`"raw" if a.resume`, `:529`) | Clone of raw | **Yes:** `:725-726`, shadow := `ck["ema"]` |
| `acquire.py` fork/resume | Same pattern as acquire3 (`:235-242` load, `:344` construct, `:355-356` resume-only restore) | Clone of loaded weights | resume only |
| `train_access.py` | Encoder from `--backbone-from` (raw or `--backbone-weights ema`) | Clone of encoder | resume only (`:157-158`) |

Consequences worth stating plainly:

- **`train.py` forks are the odd ones out.** Live₀ = parent raw,
  shadow₀ = parent EMA. The first `update` then mixes a raw-trajectory
  point into an EMA point: `shadow₁ = d(1)·EMA_parent + (1−d(1))·raw₁`
  with `1−d(1)=0.82`. Within ~100 steps the distinction is arithmetically
  gone (retention 2e-12), so for the 8000-step W2 parents this is inert;
  for any short `train.py --init-from` fork it would matter. Whether any
  historical short fork used `train.py --init-from` rather than `acquire3`
  is **UNVERIFIABLE-Mac** (worker entries); the W2 parents were long runs
  where it cannot matter (inferred from horizon × retention).
- **`acquire3` forks are self-consistent:** shadow₀ = live₀ by construction,
  equal to parent EMA iff `--parent-weights ema`. The parent's *raw* weights
  and parent's *shadow* are never both present in the child. P9's sentence
  "the resume-only restore (:725-726) does not apply [on a fresh acquire3
  fork]" is verified; the stronger statement is that no restore is *needed*
  when `--parent-weights ema`, because construction already cloned the EMA
  values into live params. With `--parent-weights raw` the child shadow
  starts at parent raw — a deliberate, recorded choice (`parent.weights`
  in config, `:731`), not a bug.
- **Fresh `train.py` shadow₀ = init weights** (pretrained backbone + random
  encoder). The ramp's fast early tracking is what makes this harmless
  after ~100 steps; at step 0 the saved checkpoint's `ema` equals `model`
  for the backbone but the encoder shadow is its random init — and
  `evaluate(0)` runs before any update (`:606-608`), with the EMA readout
  skipped at step 0 (`step_now > 0` guard, `:596`).

### 1.4 Checkpoint save / load (MEASURED-from-code)

- Save (`train.py:569-590`, `acquire3.py:804-824`): payload carries
  `"model": model.state_dict()` (raw), `"cpe": enc.state_dict()` (raw),
  `"ema": ema.shadow` (or `None`), optimizer, sampler, RNGs, config,
  parent record. Written atomically (tmp + `os.replace`); existing
  milestone files are never overwritten (`if path.exists(): return`).
  A step-0 checkpoint is saved on fresh runs (shadow = live clone at that
  point), so every fork can legally request `--parent-weights ema` from a
  step-0 parent — it would load the init clone, not an average.
- Load for forking (`acquire3.py:494-503`, `weights_of`): start from raw
  `model`/`cpe`, then for each `k,t` in `ck["ema"]` split `model.`/`cpe.`
  prefix (`k.split(".",1)`) and overwrite the target tensor, cast to the
  raw tensor's dtype. Keys in the shadow with no counterpart are **not**
  checked here (contrast `eval_upb_native.py:482-487`, which fails closed).
  The anchor teacher is built the same way from the same `--parent-weights`
  selection (`:602-606`) — so with anchors on, student₀ and teacher are the
  same function by construction (the §28 calibration identity,
  `objective3.py:21-25` header; EMA-adjacent only through this selection).
- Load for resume: raw weights + optimizer + step + sampler + RNGs +
  shadow overwrite (above). `ema_decay` is resume-locked in acquire3
  (`RESUME_LOCKED`, `:72`) and in train.py's exact-resume checks
  (`:450`); changing decay mid-run on resume is refused in both.

### 1.5 Update call sites and step index (MEASURED-from-code)

| Site | Order per step | Step fed |
|---|---|---|
| `train.py:619,644-646` | `step+=1` → loss/accum → clip → `opt.step()` → `ema.update(step)` | post-increment global step (1-based) |
| `acquire3.py:906,957-959` | `step+=1` → loss → clip → `opt.step()` → `ema.update(step)` | same |
| `acquire.py:475`, `train_access.py:222` | same pattern | same |

EMA update is once per optimizer step (not per micro-batch; `accum` loops
inside the step in `train.py`, so with `--accum k` the shadow sees one
update per k micro-batches — recorded for completeness; acquire3 has no
accumulation). Update happens *after* `opt.step()`, i.e. the shadow tracks
post-step weights. Save/evaluate at step s therefore store a shadow that
includes update s.

Resume + ramp interaction: on resume, `step` is restored to the checkpoint
step and the next update uses `step+1`, continuing the ramp. There is no
EMA-specific state beyond the shadow tensors and the step counter — no
update count is stored separately (the step counter *is* the count, because
update is called exactly once per step from step 1; verified in both loops).

### 1.6 Named set — what is and is not tracked (MEASURED-from-code)

```python
# train.py:525-526   (= acquire3.py:701-702)
named = {f"model.{k}": p for k, p in model.named_parameters() if p.requires_grad}
named.update({f"cpe.{k}": p for k, p in enc.named_parameters()})
```

- `model.*`: backbone `FlowLM` parameters **with `requires_grad` at
  construction**. In `train.py` the conditioner text table is frozen before
  construction (`:516`) so it is excluded — matching "never trained, never
  decayed". In `acquire3`, `set_scope` (`:200-220`) has already frozen
  everything outside the scope (selective layers/modules, frozen modules),
  so the shadow covers exactly the trainable backbone subset; a selective
  fork's shadow cannot move frozen weights even in principle. Frozen
  backbone params are delivered raw (they equal the parent's by definition
  of the fork load).
- `cpe.*`: **all** encoder parameters, no `requires_grad` filter. In
  practice every encoder param is trainable in both trainers, so the
  asymmetry is currently inert — but it means a future frozen-encoder
  variant would still EMA (and, via `weights_of`, overwrite) those tensors.
  Recorded as a latent difference from upstream (§3), not a live defect.
- Buffers excluded everywhere: `emb_mean/emb_std`, the fixed flow loss
  weight (`objective3.py:13-16`: "it has no parameters: it cannot enter …
  an EMA" — verified, the tensors are buffers). Mimi is a separate module
  (`make_model` returns it apart) and is never in `named`.
- **C2 progress heads (`acquire3.py:692-699`): excluded.** The heads are
  built at `:682-699` and their optimizer group at `:698-699`, but `named`
  (`:701-702`) is constructed from `model`/`enc` parameters only, and the
  heads are submodules of neither — so they cannot enter `named` under any
  ordering. They are saved raw-only
  (`payload["progress_heads"]`, `:815-816`), restored on resume with strict
  key checks (`:709-718`), and have no EMA arm in any evaluator (greps for
  `progress_heads` in eval paths: none — serving never sees them, per the
  `:679-680` comment, consistent with `objective3.py:151-152`). The heads'
  optimizer group is resume-locked via `lr_progress_heads`
  (`RESUME_LOCKED`, `:73`); the EMA itself needs no lock for them because
  they are untracked.
- `train_access.py:148`: shadow = `cpe.*` only (backbone frozen throughout);
  the saved `ema` therefore contains encoder tensors only, and a later
  `--parent-weights ema` fork from such a checkpoint overwrites only
  encoder tensors in `weights_of` (backbone silently stays raw). Whether
  any production fork consumed a train_access checkpoint this way is
  **UNVERIFIABLE-Mac**.

### 1.7 What "EMA" arms in batteries actually evaluate (MEASURED-from-code + receipt-backed)

- `scripts/eval_upb_native.py --weights {raw,ema}` (default `raw`):
  `ema` overwrites model/cpe tensors from `ck["ema"]` with a fail-closed
  counterpart check (`:479-487`). This is the evaluator behind the
  free-running batteries.
- The C2 shootout battery evaluated **EMA weights** for both arms and the
  parent reference (`C2_ARMS_RECEIPT`: `SA-N28-C2BATT{A0,A1}-EMA`;
  `reviews/20261229_night/stage0/C2_READOUT_RECEIPT.md:3-4` "500 steps from
  D3A3000-EMA … EMA weights"). Under §1.2, A0-EMA ≈ mean of ~the last 57
  raw steps with parent retention 1.7e-18; D3A3000-EMA is the shadow of a
  3000-step run (§4.5). The raw-vs-EMA battery pair for A0 remains the
  owed discriminator (P9 §"smallest causal test", as corrected by its
  errata: it tests variance amplification for the C0→A0 delta, and parent
  retention only against a constant-decay fork that does not yet exist).
- `train.py evaluate()` reports both raw and EMA dev losses via `swap()`
  (`:592-603`); `acquire3` dev losses are raw-only. Historical "dev_ema"
  numbers therefore exist only for `train.py` runs (W2 parents) —
  receipt-backed via `progress.jsonl` schema, payloads UNVERIFIABLE-Mac.

## 2. Corrections/refinements to P9 (PREPROCESS_AUDIT)

P9's arithmetic and its fork observation are confirmed (§1.2, §1.3). Three
sharpenings:

1. **"Shadow cloned from live params loaded from parent EMA" — true for
   acquire3, incomplete as stated.** With `--parent-weights raw` (still
   used: e.g. the R10 consolidation entries request `raw`,
   `experiments/r9/v3/queued/overnight_20261210_worker1.json`) the acquire3
   fork shadow starts at parent *raw*. And `train.py` forks start at
   parent raw live + parent EMA shadow (split start, §1.3). Any sentence of
   the form "UPB forks start shadow=parent-EMA" needs the trainer +
   `--parent-weights` qualifier.
2. **The first-step decay is 0.1818, not 0.18 at "step 1" as P9 wrote**
   ("At step 1 the decay is 0.18" — P9 was right; the test's 0.1 at step 0
   is the never-fed value). No numerical consequence for P9's products
   (recomputed here with s=1..N: identical to P9's to quoted precision).
3. **P9's "delivery switched from long-average to recent-average" (C0→A0)**
   is superseded by its own errata §2: C0 is not A0's parent (D3A3000-EMA
   is; C0 is a sibling 500-step fork). Between C0-EMA and A0-EMA both are
   ~57-step recent averages; the delivery confound for the C0→A0 delta is
   variance, not mean shift. The long-average→recent-average switch is
   real only for parent-vs-child readings (D3A3000-EMA → A0-EMA), where it
   is now quantified: window 334 (s=3000, if D3A3000 is one 3000-step run) or
   ~57×(#chain forks) (§4.5) vs 57.

## 3. Upstream Kyutai — foundation and current trainer (MEASURED-from-code on `cf3c180`)

### 3.1 Current trainer (`training/checkpointing.py:21-64`, `training/train.py:140,315-316`)

- `EMA(model, decay)`: shadow = `{k: p.clone().float() for k,p in
  model.named_parameters() if p.requires_grad}` — clone of live at
  construction, float32, params-only (no buffers). Identical construction
  to UPB's, minus UPB's `cpe.*` prefixing and unfiltered encoder set.
- `update(model)`: constant decay every optimizer step
  (`torch._foreach_mul_(shadows, self.decay)` + `add_(alpha=1-decay)`),
  called once after `optimizer.step()` (`train.py:315-316`). No step
  argument, no ramp, no cap. Default `ema_decay=0.999`, 0 disables
  (`args.py:207`).
- Resume (`load_checkpoint`, `checkpointing.py:112-130`): model + optimizer
  (sidecar `optim_*.pt`, newest only) + EMA shadow restored; returns the
  checkpoint step. RNG state is *not* in the upstream payload (no
  `rng_*` keys — verified by reading `save_checkpoint:68-99`); UPB's
  exact-resume contract is strictly stronger here.
- Export (`export_pocket_safetensors:133-148`): if an EMA exists, its
  `flow_lm.*` shadow tensors overwrite the raw flow state in
  `model.safetensors` — **released/exported weights are EMA weights**
  whenever EMA was on. Raw weights survive only inside `checkpoint_*.pt`
  payloads. (UPB has no equivalent auto-export; delivery is the sovereign
  `--weights`/`--parent-weights` choice, §1.7.)
- Fine-tune seeding (`args.py:233-235`, `builders.py:131-142`
  `_load_flow_lm_state`): `init_from_use_ema=True` by default — a fork
  seeds live weights from the parent's EMA shadow (falling back to raw if
  the checkpoint carries none), the direct ancestor of UPB's
  `--parent-weights ema` default. Upstream distillation likewise defaults
  `distill_teacher_use_ema=True` (`args.py:225-227`). Note upstream's
  fallback is *silent* (raw if no EMA); UPB's `weights_of` hard-fails
  (`acquire3.py:497-498`). UPB is strictly fail-closed here.
- `load_state_dict` subtlety (`checkpointing.py:40-64`): keys missing from
  the checkpoint are *dropped* from the shadow rather than left at fresh
  init (comment cites frozen-head distillation). UPB's restore
  (`ema.shadow = {k: t… for k,t in ck["ema"].items()}`) replaces the whole
  dict — same net effect (shadow ≡ checkpoint contents), reached by
  assignment instead of key-filtered copy. No divergence in outcome.

### 3.2 The original foundation (MEASURED + UNVERIFIABLE boundary)

The released Pocket TTS weights UPB builds on (`make_model` →
`build_models` with `start_from_pretrained=True`, `train.py:341-352`) are,
by §3.1's export rule, the EMA shadow of Kyutai's foundation training run
**if** that run used the same checkpointing code with EMA enabled —
inferred, strongly (the export code has no raw-preference path), but the
foundation run's own steps/decay/config are **UNVERIFIABLE-Mac**: no
foundation training config, step count, or EMA setting exists in this
checkout or the upstream clone (the `pocket_tts/config/*.yaml` files carry
architecture, not training EMA settings; grep verified). What can be
stated: whatever its horizon, upstream's constant 0.999 with a long
foundation run gives parent/initial retention 0.999^N which is <1e-3 for
N>6900 — indistinguishable in kind from UPB's ramped long-run behaviour
(retention ~1e-25 at 3000, window ~1000 at the cap). For foundation-scale
horizons the two schedules converge to "average of the last ~1000 steps";
they diverge exactly at UPB's fork scale (100–1000 steps), which is the
scale UPB added.

## 4. Historical reconstruction, era by era

### 4.1 Pre-UPB-native era: no EMA anywhere in this repo (MEASURED-from-code via git)

- `scripts/train_upb_native.py` schema `/1` (commit `b704a677`, the
  predecessor `train.py`'s docstring names, `train.py:4`): checkpoints carry
  model/cpe/optimizer but no `ema` key; grep of the file at that revision
  shows no EMA class, decay, or shadow (verified via `git show`).
- CPE distill trainer (`runtime/cpe/bin/train_cpe_distill.py`, imported by
  both UPB trainers for data caching): no EMA (grep: no hits beyond
  substring noise in docstrings — verified this pass).
- Adapter/interface trainers (§4.2): no EMA.

So "what preceded the ramp" in UPB's own code is: **nothing — EMA and its
ramp arrived together** in `0e369e68`, explicitly listed as a revision-2
contract repair ("keeps an EMA and restores the Python sampler RNG on
resume", commit body). The ramp form `(1+t)/(10+t)` is the standard
from-scratch EMA warmup; whether it was copied from a specific external
source is not recorded in the commit or code comments (no comment on
`ema_decay_at` itself) — **inferred intent only**.

### 4.2 Mixed21/Mixed23 era (MEASURED-from-code; delivery raw)

- `scripts/train_mixed_segmentation_distill.py` (Mixed-segmentation
  interface migration, frozen Unigram teacher): plain AdamW training loop,
  saves `mixed_interface.safetensors` (raw tensors, `save_file` at `:200`);
  no EMA class, no shadow, no decay flag (grep verified: the only
  `ema`-substring hits are `remap`).
- `scripts/train_interface_atomic_factorized.py` and
  `scripts/train_segment_interface_atomic_factorized.py`: adapter-only
  saves (`{arm}_interface.safetensors`, raw adapter weight); EMA grep
  count 0 in both (verified).
- Delivery for the era is therefore **raw weights by construction** — there
  was no shadow to deliver. Mixed23's published inference weights
  (`docs/MODEL_REGISTRY.md` lineage; `fdb3e524` "record completed mixed
  interface training") are raw adapter/backbone states. The exact worker
  commands/horizons for Mixed21/23 base training are **UNVERIFIABLE-Mac**
  (entries live worker-side; the trainers above are the deployable code and
  they have no EMA to configure). Any claim that Mixed-era checkpoints were
  EMA-averaged is falsified by the trainer code itself.

### 4.3 G1 / W2 parents — first UPB EMA (receipt-backed + MEASURED-from-code)

- Recipe: `upbn/train.py` rev2, `--ema-decay` default 0.999 **ramped**,
  8,000 steps (`docs/MODEL_REGISTRY.md:15-17`: W2-HYBRID `checkpoint_008000`,
  W2-HYBRID-P2, W2-FLAT, all 8,000 steps; SHAs recorded there).
- At s=8000: decay 0.99888, window ≈898 steps, init retention
  Πd(s) ≈ 0 (computed; <1e-30). G1-EMA is thus a genuine long-run average
  of the final ~900 steps — the only UPB-era EMA that is comparable in kind
  to upstream's constant-decay long-run shadow.
- Delivery: both raw and EMA readouts exist by design — the raw-against-EMA
  diagnostic (`experiments/nc1/readout_ema.sh`, `reviews/20261213_ema/specs/`)
  evaluates `G1-RAW` vs `G1-EMA` plus every fork arm in both weights, and
  downstream forks overwhelmingly request `--parent-weights ema` from
  `checkpoint_008000` (specs `spec_w1_e1.json`/`spec_w2_e1.json` sampled:
  K0Lcb/K0Lc train entries `--parent-weights ema`, 2000 steps). Which single
  weight set constitutes "G1" for any given downstream receipt is
  per-entry (**receipt-backed where the spec survives in-repo;
  UNVERIFIABLE-Mac for worker-only entries**). G1-original's historical
  frontend is a separate axis (`reviews/20261214_prosody/G1_IPA_PROVENANCE.md`,
  not re-read here) and does not affect EMA claims.
- The `train.py` fork split-start (§1.3) applies to any `--init-from` fork
  of G1; the E1-spec forks above are `acquire3` (run.sh train → acquire3),
  so they started shadow₀=live₀=parent-EMA. Inferred inert at 2000-step
  horizon either way (retention <1e-20 by step 1000).

### 4.4 SEQSTEP chain and D3A3000 (receipt-backed; chain topology partly UNVERIFIABLE-Mac)

- D3A3000 = `SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt`
  (`docs/SUPERVISED_TRACK.md:2860-2861`, sha `cdcf1bf10e…` truncated there;
  full identity UNVERIFIABLE-Mac). "D3A3000-EMA" in batteries = `--weights ema`
  on that checkpoint (`reviews/20261229_night/stage0/build_c2arm_entries.py:12`
  CK path; `build_e4_entries.py:97` arm naming `…3K-EMA`).
- The SEQSTEP lineage is a chain of sequential `acquire3` forks (SEQSTEP3 →
  SEQSTEP3TRIM25P → SEQSTEP4AR → SEQSTEP5D3AAR naming per
  `SUPERVISED_TRACK.md` §§54–56; each step documented as 500 steps where
  stated, e.g. SEQSTEP4AR "500 steps seed 23", §56). **Unverifiable-Mac
  fork:** whether `checkpoint_003000` is (a) one 3000-step `acquire3` run
  (step counter 0→3000, one ramp: shadow window at delivery ≈300, parent
  retention 1.8e-25) or (b) the sixth 500-step fork in a chain (step reset
  each fork: delivered shadow window ≈57, parent-of-last-fork retention
  1.7e-18, earlier ancestors present only through the raw trajectory).
  The `checkpoint_003000` filename proves the *child run's* step counter
  reached 3000 (checkpoints are named by the run's own step,
  `acquire3.py:805`), which favours (a) — a chain of 500-step forks would
  produce `checkpoint_000500` files (cf. PAR =
  `SEQSTEP3TRIM25P-S23/train/checkpoint_000500.pt`, `SUPERVISED_TRACK.md:2860`).
  Marked **inferred (a)**, falsifier: the run's `config.json`
  (`steps`/`parent.step`) on the worker. Either way D3A3000-EMA contains
  no measurable weight from before its own run's step ~100 (retention
  ≤2e-12 under both readings) — it is a delivery average of its final
  window only, and A0/A1's parent-EMA load inherits exactly that.
- Every SEQSTEP fork used `--parent-weights ema` where specs survive
  (receipt-backed sampling, §4.3); each fork reset step/optimizer/shadow
  per §1.3. The chain's cumulative knowledge therefore travelled through
  **raw trajectories**, with EMA acting only as each generation's delivery
  average and next generation's init — never as a cross-generation average.
  (Inferred from fork semantics + sampled specs; a worker-side entry
  requesting `raw` would break the pattern for that link —
  UNVERIFIABLE-Mac exhaustively.)

### 4.5 Pilot C0/C2 and shootout A0/A1 (receipt-backed)

- Pilot (M0, `reviews/20261229_night/stage0/PILOT_M0_PREREG.md`; STATE S74-24):
  C0/C2/D3 matched 500-step arms. C2 = progress/ending heads on
  (`--progress-weight/--ending-weight > 0`); C0 = plain continuation
  control; both `--parent-weights ema` forks of D3A3000 in the shootout
  builder's preserved form (`build_c2arm_entries.py:23`: `--seed 23
  --twin-weight 0 --parent-weights ema --anchor-vel-weight 1.0
  --anchor-eos-weight 0.01 --steps 500 --save-every 250,500
  --allow-existing-language`).
- Shootout A0/A1: identical opts, A1 adds C2 weights 1.0/1.0, heads lr
  1e-3 (`C2_READOUT_RECEIPT.md:34`); 500 steps from D3A3000-EMA on labeled
  D1-clean pools (`:3`). Battery evaluated **EMA weights**
  (`SA-N28-C2BATT{A0,A1}-EMA`, `:4`). Decay: default 0.999 ramped (no
  entry overrides `--ema-decay` — sampled command verified; exhaustively
  UNVERIFIABLE-Mac only for worker-mutated copies).
- Delivered A0-EMA/A1-EMA ≈ last-~57-steps averages (window at s=500),
  parent retention 1.7e-18. The C2 heads in A1 are raw-only (§1.6) and
  were dead at delivery (serving never loads them) — A1's battery numbers
  measure the *backbone/encoder* shadow, heads discarded. This is by
  design (heads are training-time diagnostics, `objective3.py:151-152`)
  and is now stated explicitly because "A1-EMA" could otherwise be misread
  as including an averaged head.

### 4.6 Current `acquire3` recipes (MEASURED-from-code; defaults)

- `--ema-decay` default 0.999 ramped; `--parent-weights` default `ema`;
  `--steps` default 1000, typical supervised continuations 100–500 steps
  (`docs/SUPERVISED_TRACK.md` passim, e.g. `:1852` "500 steps, save-every
  100,250,500"; `NEXT_CYCLE.md:220` 2000-step R6P-class runs).
- At the canonical 500-step horizon: delivered EMA window ≈57 steps,
  parent retention 1.7e-18 — i.e. **current UPB "EMA" delivery is a short
  trailing average of the fork's own raw trajectory, not a smoothed
  continuation of the parent**. At 2000 steps: window ≈215, retention
  ~1e-23 (computed). Only ≥8000-step runs recover upstream-like semantics.
- Guided-EOS (D3, `acquire3.py:152-157`) and C2 heads changed the objective
  around the EMA but not the EMA itself: `ema_decay` remains resume-locked
  (`:72`), the class/schedule/call sites are untouched since `0e369e68`
  (blame-verified; intervening commits `2f8661b8`, `73047ebc`, `0f9ba44e`,
  `3b71fceb`, `d3b03f7a`, `fd47c191` touched RNG/flow-skips, rolling saves,
  contracts and heads — none touched lines 176–177/319–336).

## 5. Cross-cutting audit points

1. **No test pins the fork semantics.** The only EMA test asserts the two
   schedule endpoints (`test_upbn_encoder.py:328`: s=0→0.1, s=100000→cap).
   Nothing tests: first-fed step (1, not 0), init clone source per trainer,
   the `train.py` elif fork restore, acquire3 fork non-restore, resume
   ramp continuation, progress-head exclusion, or `weights_of` prefix
   handling. A mutation swapping acquire3's fork to restore the parent
   shadow would pass the current suite while changing delivered weights
   whenever `--parent-weights raw` is used. (Verified: grep of `tests/`
   for the EMA class/`weights_of` finds only the schedules assertion;
   `shadow_stop` hits in `test_cfg_tomography.py` are an unrelated
   stopping diagnostic.)
2. **`weights_of` asymmetry:** fork-load overwrites without counterpart
   checks (`acquire3.py:499-502`); eval-load fails closed
   (`eval_upb_native.py:483-486`). A shadow containing an encoder key under
   `model.` (or vice versa) would silently misroute targets in
   `weights_of` via the `group == "model"` test — currently impossible by
   construction (shadow keys come from `named`), recorded as fragility,
   not a live defect.
3. **`train.py` fork live/shadow split (§1.3)** is the single place where
   UPB's two trainers observably differ in EMA semantics. It is benign at
   ≥1000-step horizons and undocumented in code (the `elif` has no comment;
   the resume branch's intent is documented at `:436-438`, the fork branch
   is not). If a future short `train.py --init-from` screen is run, its
   early shadow is a raw/EMA chimera for the first ~50 steps.
4. **Upstream divergence summary (one line):** decay constant vs ramped
   (binds only <8990 steps — i.e. always, in UPB practice); fallback on
   missing EMA silent vs hard-fail (UPB stricter); RNG in checkpoint absent
   vs present (UPB stricter); export = shadow always vs sovereign choice
   (UPB more flexible); encoder in shadow vs backbone-only (UPB's encoder
   *is* the model being trained — upstream has no equivalent module).
   D10's "Low-medium alone; delivery mechanism for D1" plausibility is
   unchanged by this archaeology; what changes is that the mechanism is
   now exact: at 500 steps the ramped shadow is 61%-parent-retaining
   under constant decay vs 1.7e-18 under UPB's ramp — a constant-decay
   fork arm would be a *different delivery*, not a tuning tweak.

## 6. NOT VERIFIED / UNVERIFIABLE-Mac gaps

1. Foundation run config (steps, decay, whether EMA was on): no source in
   repo or upstream clone; §3.2's "released = EMA export" is inferred from
   export code.
2. D3A3000 single-run vs chain reading (§4.4): filename favours single
   3000-step run; `config.json` on worker settles it.
3. Worker entry commands for Mixed21/23 base training, G1's original
   `train.py` invocation (`--ema-decay` override?), and any
   `train_access`-checkpoint consumption: trainers prove the *mechanism*;
   per-run overrides are UNVERIFIABLE-Mac.
4. Checkpoint payloads (actual shadow contents, `dev_ema` histories of W2
   runs): worker-side; nothing here re-measures a delivered shadow.
5. Whether any historical battery "EMA" arm was generated with
   `--weights ema` vs a swapped export: evaluator code + receipt naming
   (`…-EMA` arm ids) support `ema`; per-entry commands for the oldest
   batteries are worker-side.
6. Intent behind `(1+t)/(10+t)` constants: no comment/commit text records
   a source; from-scratch-warmup reading is inferred from form.

## 7. Timeline

| When | What (evidence) |
|---|---|
| Foundation (pre-2026, upstream) | Kyutai trains english foundation; released weights = EMA-shadow export under constant 0.999 (export rule MEASURED; run config UNVERIFIABLE-Mac) |
| Mixed21/23 era (pre-2026-12-09, this repo) | Interface/segmentation trainers, **no EMA**; delivery raw safetensors (MEASURED-from-code) |
| 2026-12-09 `0e369e68` | `upbn/train.py` rev2 created: EMA class + ramp `(1+s)/(10+s)` cap 0.999 + `elif` fork restore + resume restore, all in one commit (MEASURED, blame) |
| W2/G1 parents (Dec 2026) | 8,000-step `train.py` runs; ramp reaches 0.99888; G1-RAW/G1-EMA both read out (receipt-backed, `MODEL_REGISTRY.md`, `20261213_ema` specs) |
| 2026-12-10 verification | `acquire3`/`objective3` rev3: EMA imported unchanged from `train.py`; `--parent-weights` default flips raw→ema vs `acquire.py`; resume-lock includes `ema_decay` (MEASURED-from-code) |
| SEQSTEP chain → D3A3000 (Dec 2026) | Sequential 500-step-class acquire3 forks (--parent-weights ema where specs survive); D3A3000 delivered as `checkpoint_003000` EMA, window ~300 if single run (inferred) |
| Pilot C0/C2 → shootout A0/A1 (2026-12-29) | 500-step forks of D3A3000-EMA; battery on EMA weights (window ~57, retention 1.7e-18); C2 heads raw-only, excluded from shadow (receipt-backed + code) |
| Current upstream `cf3c180` (2026-12-28) | Constant 0.999, no ramp; EMA export default; `init_from_use_ema=True` (MEASURED-from-code) |
| Current UPB (HEAD `6b1b55dc`) | Ramped EMA unchanged since birth; acquire3 forks clone-from-loaded-weights, resume restores shadow+step+RNG (MEASURED-from-code) |

*Ownership: this file only (`reviews/20261229_ema/EMA_HISTORY.md`). No other
files written; no SSH/GPU; no commit.*
