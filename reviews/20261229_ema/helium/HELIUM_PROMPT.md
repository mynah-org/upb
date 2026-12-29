You are Helium XHigh, independent scientific reviewer. Challenge the EMA investigation below — do not approve by default. Context: UPB TTS uses short acquisition forks (100-500 steps) from a parent checkpoint. Its EMA (upbn/train.py ema_decay_at = min(0.999,(1+step)/(10+step)), shadow cloned from parent at fork, step reset to 0) has parent contribution 1.7e-18 at 500 steps vs upstream Kyutai constant-0.999's 0.606. EMA is delivery-only (shadow never feeds training). One clean paired RAW-vs-EMA readout exists (D3A3000@3000, n=188: trail>2s -6.38pp CI excludes 0 but seed-11-only; caps CI includes 0). No paired RAW/EMA retention or phonetic readout exists anywhere.

Confirm in your first line that you received the END OF INPUT marker and how many FILE sections you received. Address with SEPARATE verdicts per hypothesis: (H-a) EMA delivery explains part of the historical early-acquisition trough; (H-b) EMA explains late degradation in long chains; (H-c) EMA (window/variance) contributes to EOS instability (terminal trails/caps); (H-d) a different delivery (fixed decay / carried state / checkpoint averaging) would improve acquisition+retention+EOS simultaneously rather than trade them off. For each: plausible / implausible / untestable-as-stated, the concrete falsifier, and the cheapest decisive measurement. Also challenge: the reconstruction-from-saved-raws design (EMA_ALTERNATIVES_LAN E2), the E0/E1/E2 ordering vs Gate-0/H3, and any overclaimed conclusion in these documents (incl. the kernel math). Distinguish measured facts from hypotheses; end with a ranked verdict (no GO granted). Read-only review.


===== FILE: reviews/20261229_ema/EMA_HISTORY.md =====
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


===== FILE: reviews/20261229_ema/EMA_KERNELS.md =====
# EMA weighting kernels — exact derivation and diagnostics

Module: `reviews/20261229_ema/ema_diagnostics.py` (pure stdlib).
Tests: `tests/test_ema_diagnostics.py` (`python3 -m pytest -q tests/test_ema_diagnostics.py`).
This note derives the kernel delivered by the UPB trainer's EMA, tabulates it
for the four canonical fork scenarios, and states what "EMA delivery" actually
averages at the 100–2000-step continuation scales UPB uses.

## 1. Convention verified against `upbn/train.py`

- Decay rule (train.py:176): `ema_decay_at(step, decay) = min(decay, (1+step)/(10+step))`.
- Update (train.py:325–328): `shadow.mul_(d).add_(p, alpha=1-d)`, once per optimizer step.
- Call site (train.py:618–619, 644–646): the loop body does `step += 1` **before**
  `ema.update(step)`. The update therefore uses the **post-increment** step:
  a fresh fork applies decays at steps `1..N`; a run resumed with restored
  step `S0` applies `S0+1 .. S0+N`. The module encodes this as
  `first_step_index=1` (a parameter, so the alternative pre-increment
  convention can be costed — see the mutation test).
- Shadow initialisation:
  - fresh `EMA(...)` clones the live weights, i.e. the parent **raw** weights
    (train.py:322);
  - fresh fork from a parent checkpoint carrying an EMA shadow: train.py:540–541
    overwrites the shadow with the **parent shadow**, step stays 0 (ramp restarts);
  - true resume: train.py:530–539 restores step counter **and** shadow.
  The kernel numbers are identical for `parent_raw` vs `parent_shadow` inits;
  only the vector the parent weight multiplies changes. Both inits are carried
  through every receipt so the distinction is never silent.

## 2. Derivation

With decays `d_1..d_N` applied in order to raw iterates `p_1..p_N` and initial
shadow `s_0`, the recurrence `s_k = d_k s_{k-1} + (1-d_k) p_k` unrolls to

```
s_N = W0 * s_0 + sum_j w_j p_j,
W0  = prod_{k=1..N} d_k,
w_j = (1 - d_j) * prod_{k=j+1..N} d_k        (w_N = 1 - d_N).
```

The weights telescope to exactly 1. `w_j` is also the sensitivity
`||d s_N / d p_j||` per scalar parameter. Age of `p_j` at delivery is `N-j`
steps (most recent = 0); the initial shadow has age `N`.

**Closed form (ramp regime).** The cap `C = 0.999` binds only once
`(1+s)/(10+s) >= C`, i.e. at step `s* = (10C-1)/(1-C) = 8990`. Below `s*` the
decay is the pure ramp and the parent product telescopes over exactly 9
factors:

```
prod_{s=A..B} (s+1)/(s+10) = [(A+1)...(A+9)] / [(B+2)...(B+10)]   (~ N^-9),
```

with a factor `C` per step above `s*`. Consequences while in the ramp regime:

- parent weight decays **polynomially** (`~ N^-9`), not exponentially;
- mean age is `N/10 + 0.1` steps (measured identity, pinned by tests at
  `N = 100..4000`; asymptotically age/`N` has density `9(1-x)^8`, mean `1/10`);
- `ESS/N -> 17/81 ≈ 0.210` and the 90%-mass trailing window is `≈ 0.226 N`
  (`1 - 0.1^(1/9)`), both confirmed numerically below.

For the fixed upstream-style rule `d_k = 0.999`, `W0 = 0.999^N` exactly and
ESS saturates near `(1+C)/(1-C) ≈ 1999` for large `N` (1198.7 at N=4000 and
still rising, since the parent term still holds 1.8% there).

## 3. Scenario table

(a) UPB ramped fresh fork, shadow = parent raw. (b) Fixed 0.999 fresh fork.
(c) UPB ramped, parent-shadow restore + step reset (train.py:540 path) —
kernel identical to (a); the parent weight multiplies the parent *shadow*
instead of the parent raw weights. (d) True resume, ramped, step offset 3000.

| N | (a/c) parent W0 | ESS | mean age (all) | mean age (non-parent) | win90 |
|---|---|---|---|---|---|
| 100 | 2.154e-12 | 22.2 | 10.1 | 10.1 | 24 |
| 250 | 7.688e-16 | 53.7 | 25.1 | 25.1 | 58 |
| 500 | 1.669e-18 | 106.2 | 50.1 | 50.1 | 115 |
| 1000 | 3.439e-21 | 211.1 | 100.1 | 100.1 | 228 |
| 2000 | 6.899e-24 | 421.0 | 200.1 | 200.1 | 453 |
| 4000 | 1.366e-26 | 840.8 | 400.1 | 400.1 | 905 |

| N | (b) parent W0 = 0.999^N | ESS | mean age (all) | mean age (non-parent) | win90 |
|---|---|---|---|---|---|
| 100 | 0.904792 | 1.22 | 95.1 | 48.7 | — (parent > 10%) |
| 250 | 0.778703 | 1.65 | 221.1 | 119.3 | — |
| 500 | 0.606379 | 2.72 | 393.2 | 228.7 | — |
| 1000 | 0.367695 | 7.37 | 631.7 | 417.5 | — |
| 2000 | 0.135200 | 53.28 | 863.9 | 686.3 | — |
| 4000 | 0.018279 | 1198.7 | 980.7 | 924.5 | 2302 |

| N | (d) parent W0 (step0=3000) | ESS | mean age (all) | mean age (non-parent) | win90 |
|---|---|---|---|---|---|
| 100 | 0.744882 | 1.80 | 86.6 | 47.3 | — |
| 250 | 0.487238 | 4.19 | 178.9 | 111.3 | — |
| 500 | 0.250376 | 15.64 | 275.0 | 199.8 | — |
| 1000 | 0.075423 | 145.6 | 377.5 | 326.7 | 905 |
| 2000 | 0.010150 | 948.2 | 497.1 | 481.6 | 1131 |
| 4000 | 0.000493 | 1469.9 | 700.0 | 698.3 | 1582 |

## 4. Kernel mass by age bucket at N = 500 (text plot, 60 chars = 1.0 mass)

```
(a/c) UPB ramped fresh fork, shadow restored or raw — identical kernel
  parent    0.000000 |
  age 0-10  0.179479 | ###########
  age 11-50 0.436163 | ##########################
  age 51-100 0.249551 | ###############
  age 101-500 0.134807 | ########
  age >500  0.000000 |

(b) Fixed decay 0.999 fresh fork
  parent    0.606379 | ####################################
  age 0-10  0.010945 | #
  age 11-50 0.038800 | ##
  age 51-100 0.046367 | ###
  age 101-500 0.297508 | ##################
  age >500  0.000000 |

(d) UPB ramped true resume, step offset 3000
  parent    0.250376 | ###############
  age 0-10  0.027886 | ##
  age 11-50 0.095668 | ######
  age 51-100 0.107764 | ######
  age 101-500 0.518306 | ###############################
  age >500  0.000000 |
```

Sensitivity of the last raw step (`w_N = 1 - d_N`) at N=500: ramped fresh
0.01765, fixed 0.001, resumed-from-3000 0.00256. The earliest raw steps of a
ramped fresh fork carry almost no weight (`w_1 ≈ 7.5e-18` at N=500): the
small early decays `(1-d_j)` are multiplied by the product of all later
decays, which the telescoping product crushes.

## 5. Audit claim check (PREPROCESS_AUDIT P9)

Claim: ramped fresh-fork parent contribution at N=500 is ≈ 1.7e-18.
Re-derived here two independent ways (direct product; 9-factor closed form
`[(2..10)] / [(502..510)]`): **1.6690112698344028e-18**. **Agreed.**
For contrast the fixed-0.999 parent at N=500 is `0.999^500 = 0.606379` — a
factor ~3.6e17 larger. Using the wrong rule where the ramp is claimed is
exactly the mutation the test suite guards (`test_mutation_constant_decay_where_ramped_claimed_differs_materially`).

## 6. Interpretation — what "EMA delivery" averages at 500-step scale

For a fresh UPB fork at the standard acquisition length (~500 steps), the
delivered EMA is **not parent-anchored at all**. The parent (raw or restored
shadow — scenario (c) changes nothing numerically) contributes 1.7e-18: the
delivered average is a property of this fork's own trajectory alone, with

- 61.6% of mass on the most recent 50 steps, 86.5% within the last 100 steps;
- mean parameter age 50.1 steps, effective sample size ≈ 106 steps;
- the final raw iterate entering with weight 0.0176 (17.6× its fixed-decay weight).

So at 500-step scale "EMA delivery" ≈ a trailing ~100-step average of the
fork's own iterates, dominated by the last ~50. Two consequences worth
stating plainly:

1. **Warmup/transient iterates are erased, not averaged in.** The first steps
   of the fork (including any LR warmup behaviour) have essentially zero
   weight in the delivered EMA. If a fork's early phase matters, it matters
   only through its effect on later raw iterates.
2. **Fresh fork ≠ resume, qualitatively.** A true resume from step 3000 keeps
   25% of the restored shadow after 500 further steps (mean age 275), because
   the ramp there is already 0.997. A fresh fork *from the same checkpoint*
   (scenario (c), the train.py:540 shadow-restore path with step reset) keeps
   2.2e-12 of that same shadow after just 100 steps. Any pipeline that forks
   with `--init-from` semantics but expects resume-like EMA continuity is
   misreading the kernel by ~17 orders of magnitude at N=500.

Conversely, upstream fixed-decay intuition ("EMA at 500 steps is still 60%
parent, ESS ≈ 3") does not transfer to UPB's ramped rule at any fork length
tested (already by N=100 the ramped parent is 2e-12 while fixed is 0.905).

## 7. Module API (`ema_diagnostics.py`)

- `kernel_weights(n_steps, decay_rule="upb_ramped"|"fixed"|callable, init="parent_raw"|"parent_shadow", *, step0=0, decay_cap=0.999, first_step_index=1)` → dict with `parent`, chronological `steps`, applied `decays`, labels.
- `parent_contribution(...)`, `parent_contribution_closed_form(n, decay_cap=0.999, *, step0, first_step_index)` (9-factor telescope + cap tail; agrees with the direct product past the 8990 crossover, tested at N=9500).
- `effective_sample_size(...)` — `1/sum(w^2)` over **all** components incl. parent.
- `mean_age(..., include_parent=True)` — parent counts at age `N`; `False` conditions on non-parent mass.
- `sensitivity_profile(...)` — chronological `w_j = ||dEMA/d(raw_j)||`.
- `effective_window(..., mass=0.90)` — smallest trailing raw window holding `mass`; `None` when parent mass alone exceeds `1-mass`.
- `mass_by_age_bucket(...)` — `parent, 0-10, 11-50, 51-100, 101-500, >500`.
- `summarize()` — JSON-serialisable receipt (`upb-ema-kernel-diagnostics/1`) with scenarios (a)–(d) at N ∈ {100, 250, 500, 1000, 2000, 4000}.

## 8. Verification

`python3 -m pytest -q tests/test_ema_diagnostics.py` → **51 passed**,
including: weights sum to 1 (tight tol, incl. N=0/1 boundaries); booked
values 1.669e-18 (ramped, N=500) and 0.606379 (fixed, N=500) reproduced with
`abs=0.0` tolerances so they are not vacuous; closed form vs direct product
to N=9500 and step offsets 3000/8990/12000; monotonicity of parent/ESS/age;
resume direction (`fresh << resumed << fixed` parent at N=500); mutations —
constant-decay-where-ramped-claimed (factor >1e17), pre-increment index
(~10× shift), steps-only ESS (drops the parent term, >100× error at fixed
N=500). NOT verified: GPU/torch execution of `EMA.update` itself (the kernel
is derived from the recurrence algebraically; no checkpoint was loaded), and
any claim about which tensor the inference export delivers — the shadow
saved at train.py:576 is the object this kernel describes.


===== FILE: reviews/20261229_ema/RAW_EMA_EVIDENCE.md =====
# RAW vs EMA — honest evidence inventory (Mac-only reanalysis, 2026-12-29)

Status: **descriptive reanalysis of committed artifacts; zero SSH/GPU.**
Script: [`analysis_c.py`](analysis_c.py) (pure stdlib; rerun with
`--json OUT.json` to regenerate the machine-readable paired stats). This file inventories
where paired RAW/EMA comparisons exist, what they show descriptively, and
what blocks a causal reading. It does not run generation and it does not
promote any delivery policy.

Artifacts actually read: `reviews/20261229_night/stage0/{battery_v1,battery_v2,
pilot_battery,c2_battery,battery_v3eb_ar}.json`, `spec_battery*.json`,
`BATTERY_BASELINE.md`, `PILOT_RECEIPT.md`, `C2_READOUT_RECEIPT.md`,
`C2_ARMS_RECEIPT.md`, `analyze_battery.py`, `build_pilot_gens.py`,
`build_c2_gens.py`; `docs/SUPERVISED_TRACK.md` §§14.1–14.3, 16.1, 22;
`FINDINGS.md`; `STATE.md`; `docs/MODEL_REGISTRY.md`;
`reviews/20261225_eosinv/SCAN_ANALYSIS.md`; the 2026-12-14/15 milestone,
causal-suite, B1-D1, B2B-D2 and B3-D3 receipts (via
`reviews/20261221_trackc_review/export/`); upstream audits
(`reviews/20261229_night/upstream{,2}/`); H3/LAN planning docs
(`reviews/20261229_h3/`, `reviews/20261229_c3/LAN_PLAN.md`);
`~/Downloads/UPB_diagnostics_internal_20261227/manifest.json`.

## Answers up front

**(1) Is there any existing paired raw-vs-EMA generation readout at matched
steps where the only difference is delivery weights? Yes — exactly one clean
EOS-battery pair exists in committed per-row JSONs**, and it is narrower
than its headline suggests:

- **D3A3000 @3000 steps, same checkpoint file**
  (`SEQSTEP5D3AAR-S23/train/checkpoint_003000.pt`), preserve panel
  (`panel_test8`, 94 items × generation seeds 11+29 = 188 generations/arm),
  bundle `e58f996`. Raw arm `BATT-D3A3K` (no `UPB_GEN_WEIGHTS`) vs EMA arm
  `BATT-D3A3K-EMA` (`UPB_GEN_WEIGHTS=ema`) — specs
  `spec_battery.json` / `spec_battery_ema.json`, rows in
  `battery_v2.json` (arms `D3A3Kraw` / `D3A3Kema`; `battery_v1.json` rows
  for the shared arms are byte-identical, recomputed by the script).
  This is a genuine delivery-only contrast *by construction*. Recomputed
  paired result (below): **trail>2s improves (51→39/188, −6.4pp,
  95% CI [−10.6,−2.7], McNemar disc 14/2, p=0.004), but caps do not
  (14→11/188, −1.6pp, CI [−4.3,+1.1] includes 0, p=0.45), and the trail>2s
  gain is concentrated in generation seed 11** (29→19, disc 10/0) while
  seed 29 is flat (22→20, disc 4/2, p=0.69). The receipt's sentence
  "EMA is better than raw on the same parent (cap 5.85% vs 7.45%)" is true
  as point estimates and **not** established as an effect on the caps
  endpoint at this n.

- The battery's other headline pair — `D3A3Kraw` vs `D3BARema`
  (cap 7.45% vs 4.79% in `BATTERY_BASELINE.md` / `FINDINGS.md` S74-16) — is
  **not** a delivery contrast: `D3BARema` is a different checkpoint
  (`SEQSTEP5D3BAR-S23R1/train/checkpoint_003000.pt`, the R1 gallery
  weights). Checkpoint and weights vary together. It must not be cited as
  raw-vs-EMA evidence. (Computed in the script only to flag the confound:
  trail>2s 51→39 again, but the attribution is unidentifiable.)

- Earlier paired raw-vs-EMA readouts exist at checkpoint level but their
  per-row tables are **not in this checkout** (worker-local; only specs in
  `reviews/20261213_ema/specs/` and transcribed discordant counts in
  `docs/SUPERVISED_TRACK.md` §14.1): the Kabyle phonetic panels (§14.1),
  stopping localisation mixes (§14.2/14.2b), the G1/A0/A1 127-row panel,
  and the French Gate-0/B1/B2B/B3 PER curves. Section 14.1's discordants
  were transcribed and their McNemar p-values recomputed exactly here —
  all reproduce (the G1 q-marked cell recomputes to p=3.8e-6 vs the
  published bound "<0.0001", consistent).

- **No paired raw-vs-EMA retention readout exists.** Parent-panel (PV)
  retention was always read on EMA; RAW appears only on the French
  acquisition panels. **No paired raw-vs-EMA phonetic readout exists on
  the preserve/battery panel** (its probe cells are empty for every arm —
  `PILOT_RECEIPT.md`: "no calibrated cells … UNMEASURED on this panel").

**(2) Early trough / late degradation.** Non-monotonic capability-vs-steps
curves exist and are documented below (French PER U-shape with trough at
500–1,000 steps degrading by 4,000 in both RAW and EMA; PV500 caps spike in
every arm; N2 zˤ joint peaking descriptively at 3,000; Swahili retention
worsening monotonically with steps). **No historical curve can separate an
EMA-window effect from training dynamics**, because (a) the EMA window
itself grows with step (`min(0.999,(1+s)/(10+s))`: ~55 steps at 500, ~220
at 2,000, ~450 at 4,000 — §14.1/§16 preregistrations state this confound
explicitly), and (b) RAW was evaluated only at sparse points (French RAW at
500/4,000 in B1, 1,000/4,000 in B3; PV RAW never). Intermediate checkpoints
(100/250/500/1k/2k/4k) were saved but never read on RAW at the trough.

**(3) Seed variance.** Generation-seed noise is large and measured: within
the same weights, caps flip on 8–12 of 94 matched filenames between seeds
11/29 (battery `seed_sensitivity`, recomputed exactly), and the causal
suite's seeds 29/47 produced 10/127 and 8/127 caps against seed 11's 0/127
with +0.77–0.83 s mean duration. Training-seed (recipe-seed) variance is
also large: §14.1's raw→EMA direction flips between seeds (K0L zˤ joint
−22 tokens vs K0Lb +9), C1's four-seed zˤ joint spans 70–86/150, and the
seed-23 EOS-anchor replication failed outright (caps 13 vs 1,
p=0.000977). A delivery effect must clear roughly ±5–10pp on phonetic
cells and several caps on EOS batteries to exceed seed noise at historical
n — the matched battery pair's trail>2s effect (−6.4pp, seed-11-driven)
sits exactly at that boundary; its caps effect does not clear it.

## Inventory of paired RAW/EMA comparisons

| # | Comparison (same checkpoint?) | Panel / n | Metric | Seeds | Source artifact |
|---|---|---|---|---|---|
| P1 | **D3A3000@3000 raw vs EMA — YES, same file** | preserve test8, 94×2=188/arm | trail_s / capped trace | gen 11+29 | `battery_v2.json`, `spec_battery*.json` — **per-row JSON committed** |
| P2 | D3A3Kraw vs D3BARema — **NO, different ckpt (R1)** | preserve test8, 188/arm | trail_s / caps | gen 11+29 | `battery_v1/v2.json` — confounded, see text |
| P3 | §14.1 arms (G1 anchor @8000, K0/K0b@1000, K0L/K0Lb@2000, FR3, AB6n, B6d, K0s) — YES per arm | Kabyle z/s/h/q panels (150/57/…/430–434 tokens) + parent langs (94×2) | phonetic joint/marked/twin cells; parent PER + caps | gen 11 only (Kabyle); parent 11+29 | specs in `reviews/20261213_ema/specs/`; counts transcribed in `SUPERVISED_TRACK.md` §14.1; **per-row tables worker-local, not in repo** |
| P4 | §14.2 mixes + §14.2b α-line + K0X-AVG (derived weights from K0L@2000 / K0X) | zˤ panel, 146 sentences | trailing non-speech, caps | gen 11 | `SUPERVISED_TRACK.md` §§14.2–14.3 stop table; diagnostic files worker-local |
| P5 | G1/A0/A1 @8000 raw vs EMA — YES per model | matched 127-row panel | caps, duration ratio, STIT energy flags | gen 11 | `MILESTONE_READOUT_20261214.md` (export copy); raw G1 caps 18.11% vs EMA 2.36% |
| P6 | G1 raw vs EMA (subset of P5, EOS scan) | same 127, seed 11 | caps 23→3, late 41→26 (duration-ratio proxies) | gen 11 | `SCAN_ANALYSIS.md`; `FINDINGS.md` S72-04 |
| P7 | FX3/FX3b Gate-0 + CTRL/BAL (B1), B2B, B3 French curves — YES per (arm,step) where evaluated | French PER (n=100); PV retention is EMA-only | corpus PER; PV macro Δ (EMA only) | train seeds 20261209/10 (FX), 11 (B1–B3); seed-23 skipped by design | `B1_D1/B2B_D2/B3_D3_READOUT_20261215.md`; RAW grid sparse (see §Q2) |
| P8 | N2 curve RAW panels @3000/4000 (§14.2d) | K0X/K0Xb z/q/parent | preregistered primary cells | train seeds 1/2 | **pre-registered; no committed readout found in this checkout — status UNVERIFIED here** |

### P1 recomputed paired stats (the only fully recomputable pair)

`D3A3Kema − D3A3Kraw`, paired by (filename, seed), n=188 keys (94 items ×
seeds 11+29). CIs: filename-cluster bootstrap (20,000 draws, seed fixed in
script). McNemar: exact two-sided on discordants.

| endpoint | raw | EMA | diff (pp unless noted) | 95% CI | disc raw-only/EMA-only | McNemar p |
|---|---:|---:|---:|---|---:|---:|
| trail>2s | 51 | 39 | **−6.38** | **[−10.64, −2.66]** | 14 / 2 | **0.0042** |
| trail>5s | 27 | 21 | −3.19 | [−6.38, −0.53] | 8 / 2 | 0.109 |
| capped (trace) | 14 | 11 | −1.60 | [−4.26, +1.06] | 5 / 2 | 0.453 |
| trail>10s | 14 | 11 | −1.60 | [−4.26, +1.06] | 5 / 2 | 0.453 |
| trail>1s | 86 | 83 | −1.60 | [−5.85, +2.66] | 13 / 10 | 0.678 |
| trail>0.5s | 117 | 118 | +0.53 | [−2.66, +4.26] | 5 / 6 | 1.0 |
| dur_ratio<0.6 (proxy) | 5 | 6 | +0.53 | [0.00, +1.60] | 0 / 1 | 1.0 |
| mean trail_s (s) | 2.50 | 2.16 | −0.343 s | [−0.710, +0.012] | — | — |
| mean log1p(trail_s) | 0.871 | 0.806 | −0.065 | [−0.122, −0.009] | — | — |

Descriptive decomposition (same script output):

- **By generation seed:** seed 11 trail>2s 29→19 (disc 10/0, p=0.002);
  seed 29 trail>2s 22→20 (disc 4/2, p=0.69). Caps: seed 11 2→1; seed 29
  12→10. The pooled trail>2s signal is a seed-11 signal.
- **By language (trail>2s, raw→EMA):** hi 5→1/24, cs 2→0/24, yo 19→16/24,
  en 8→6/24, rw 4→3/20, sw 7→7, xh 6→6, it 0→0. Yoruba remains
  catastrophic on both weights (battery receipt: caps 33–42%, trail p50
  ~6–7 s); Italian is clean on both. No language worsens on trail>2s;
  the single adverse cell anywhere is dur_ratio<0.6 (+1 item).
- Stored battery summaries agree with the recomputation (cap rates, tail
  rates, per-language trails in `battery_v2.json`). Evaluator
  `contract_weights` is `None` in the readout JSONs for every arm — the
  raw/EMA identity of P1 rests on the queued specs (above), not on a
  field inside the battery JSON. Flagged, not fatal: the specs were
  clone-guard verified before queueing (`BATTERY_BASELINE.md`).

### P3 (§14.1) phonetic cells — transcribed, p-values recomputed

One generation seed (11) on Kabyle panels: the preregistration itself
warns a raw–EMA difference "mixes a weight effect with the sampling
path" and licenses only paired tests. Headline cells (raw→EMA):

| cell | raw | EMA | disc raw-only/EMA-only | recomputed p |
|---|---:|---:|---:|---:|
| K0L zˤ joint /150 | 108 | 86 | 29 / 7 | 0.00031 |
| K0L plain-k kept /72 | 51 | 40 | 12 / 1 | 0.0034 |
| K0b q-marked /430 | 144 | 119 | 51 / 26 | 0.0059 |
| AB6n q-marked /433 | 353 | 378 | 24 / 49 | 0.0046 (EMA higher) |
| B6d zˤ identity /150 | 119 | 131 | 3 / 15 | 0.0075 (EMA higher) |
| G1 anchor q-marked (spurious) /432 | 78 | 39 | 55 / 16 | 3.8e-6 |

Pooled: EMA marks LESS (zˤ marked p=0.0019, q marked p=0.0005 as
published); **direction is not constant across arms/seeds** (K0L loses 22
joint tokens, K0Lb gains 9; neither weight set passes the ≥100 bar in
both seeds). Parent-language stopping reverses too: anchor caps EMA/raw
10/34 (EMA far better) vs K0L 20/9 (EMA worse, p=0.012); parent PER does
not differ beyond one marginal interval (K0Lb calibrated −0.013).
§14.2 localisation (K0L@2000, zˤ panel): EMA trails later by +0.89…+1.58 s
in four constant-LR arms (caps 0→4…11) with active speech unchanged —
"speaks the same, stops later"; the decaying-LR anchored arm reverses
(−0.47 s) but confounds cool-down with stop anchoring. §14.2b's α-line and
plain-mean (K0X-AVG) tests were pre-registered; their committed readout
is the §14.3 stop table only — **no per-row α/AVG numbers in this
checkout**.

### P5/P6 (127-row panel) and P7 (French curves), transcribed

- G1-original raw caps 18.11% (23/127) vs EMA 2.36% (3/127); late-proxy
  41 vs 26 (`SCAN_ANALYSIS.md`). A0/A1 raw caps 2.36% each; EMA caps
  0.79% / 0%. Same checkpoints, gen seed 11, but G1's raw readout used its
  historical encoder/evaluator pair — cross-model rows confound more than
  weights; within-model raw→EMA rows are the paired part.
- French Gate-0: RAW ≈ EMA ≤2k steps; RAW worse at 4k (FX3 Δ+0.039,
  sign p≈1.7e-5; FX3b-2k Δ+0.0135 CI>0) — published reading: "overexposure
  lives in the weights; EMA lag secondary". B1: CTRL/BAL RAW@500
  0.1049/0.1078 vs EMA@500 0.1031/0.1096 (dead heat); RAW@4k 0.1820
  (CTRL, launch-recorded) / 0.1718 (BAL) vs EMA@4k 0.1373/0.1532.
  B2B within-arm 4k−500: EMA +0.0292 [+0.018,+0.041], RAW +0.0329
  [+0.021,+0.046]. B3: RAW@1000 0.1014 best RAW point; 4k−1000 RAW
  +0.0215 [+0.010,+0.035]. In every French cell pair, **EMA@4k ≤ RAW@4k**
  and the two agree at ≤1–2k. PV retention macro exists for EMA only.

## Single-arm EMA-only results often misread as EMA evidence

These contain **no raw twin**; contrasts inside them are about something
else. Citing them for or against EMA delivery is a category error.

| Artifact | What it actually contrasts | Why it gets misread |
|---|---|---|
| `pilot_battery.json` (C0/C2/D3) | eos_weight 0.1/0.2 and guided-EOS, 500 steps from D3A3000-EMA, **all EMA delivery** (`build_pilot_gens.py`: `UPB_GEN_WEIGHTS=ema`) | "EMA battery" label; arm names look like weight arms |
| `c2_battery.json` (A0/A1) | progress/ending heads on/off, 500 steps, **all EMA delivery** | same |
| `battery_v3eb_ar.json` (ARZH3, EB3) | Arabic panel (n=32, 1 seed) and E-B prompt-trim panel (n=94, 1 seed) vs battery — different panels/checkpoints | sits in the same JSON family as v1/v2 |
| N2 EMA curve (§16.1) | steps 2k→4k **on EMA only** (raw §14.2d readout not found committed) | read as a training-dynamics curve; EMA window grows with step (confound stated in prereg) |
| Downloads diagnostics pack (2026-12-27) | single checkpoint `SEQSTEP5D3BAR-S23R1` @3000, `weights: ema`, 12 rows, `checkpoint_label: None` on every row | 12-row listening pack; no arm labels distinguish raw/EMA — **usable as EMA-only illustration, never as paired evidence** |
| Gallery/release EMA readouts (G1/A0/A1 EMA table, A1 causal suite) | boundary conditioning / model identity, EMA delivery fixed | "EMA caps 0%" cells quoted without the raw twin (P5 supplies it only for caps) |
| `FINDINGS.md` S74-16 battery line | D3b-R1-EMA vs D3A3K-raw **point estimates across checkpoints** | reads as a delivery effect; it is P2 (confounded) |

## Q2 detail — non-monotonic curves and the EMA-window confound

Curves showing capability rising then falling (or spiking) with steps:

1. **French PER (FX3/FX3b; CTRL/BAL; B2B; B3).** Trough at 500–1,000 steps
   (PER ~0.10), degradation by 4,000 (EMA +0.03…+0.04 over trough; RAW
   worse). B3 locates the EMA trough at 1,000 (0.0984) with RAW agreeing
   (0.1014). Intermediate checkpoints 100/250/500/1k/2k/4k exist; **RAW
   was read only at 500 & 4k (B1) and 1k & 4k (B3)** — the 100/250 RAW
   points that would test an early-acquisition trough on raw weights were
   never generated ("RAW at 100/250/1k (not evaluated)" — B1 receipt).
2. **PV500 caps spike.** Parent-panel caps fail at 500 steps in every B1–B3
   arm (Δ+6…+9 vs W2) while PV macro PER is clean and French caps sit at
   floor (1/100). t*=500 remains unverified for exactly this reason.
   PV was read at 500/4k only; 100/250 PV exists on disk, unread.
3. **N2 Kabyle (EMA).** q joint climbs 2k→3k→4k in both seeds (61/55 →
   81/93 → 120/121 of 434); zˤ joint descriptively peaks at 3,000
   (116→110, 121→117) with **no rule reading 3k-vs-4k** ("peaks at 3,000
   is not concluded" — §16.2); Swahili retention worsens monotonically
   (+0.03/+0.05 @3k → +0.083/+0.086 @4k, CIs exclude 0 @4k both seeds).
4. **B1/B2B/B3 PV4000 retention failure** (+0.020…+0.025 macro at 4k,
   clean at 2k) invariant to replay composition, LR schedule and donor
   dose — with the receipt's own causal-scope correction: step count,
   replay overexposure, TF/free-running mismatch and EOS drift remain
   confounded.

Why none of these separates EMA-window from training dynamics: the ramped
decay `min(0.999,(1+s)/(10+s))` makes the averaging window a function of
step (~55@500, ~110@1k, ~220@2k, ~450@4k; parent share <1e-15 by step 500
— §14.1). An EMA curve therefore mixes "more training" with "longer
average" by construction, and the one arm family that could break the tie
(RAW read at every step) was read sparsely. The §14.2b plain-mean test
(K0X 2k/3k/4k raw average vs its components) is the only historical design
aimed at "averaging itself damages stopping" — its numeric readout is not
in this checkout.

## Q3 detail — seed variance calibration

- **Generation-seed (sampling) noise, battery:** within identical weights,
  seed 11 vs 29 flips the cap outcome on 8–12/94 filenames (P1 arms:
  raw 12, EMA 9, D3b 8 — recomputed, matches stored `seed_sensitivity`);
  median |log duration ratio| spread 0.054–0.085. Pilot/C2 EMA arms show
  the same floor (caps discordant 2–10/94). Caps are "seed-lottery items"
  (battery receipt) — a 3-cap net difference (P1) is inside this floor.
- **Generation-seed noise, 127-row panel:** gen seeds 29/47 give 10/127
  and 8/127 caps vs seed 11's 0/127, mean duration +0.77–0.83 s (causal
  suite CPU follow-up; seed-11 identity verified 127/127, so not a staging
  artifact). §14.2c: 32% of G1-EMA normal stops land on seed-shared frames.
- **Training-seed noise:** §14.1 direction flip (above); C1 four seeds
  zˤ joint 70/81/71/86 (range 16/150 ≈ 10.7pp at identical recipe);
  N2 two-seed Swahili @4k agrees (+0.086/+0.083 — a rare consistent cell);
  EOS-anchor seed-23 replication reverses seed-11 (caps 13 vs 1).
  B1–B3 deliberately skipped seed 23 (adaptive rule), so **the French
  4k-degradation curve has no second-seed replication at all** — its
  seed robustness rests on FX3/FX3b (different donor dose) only.
- **Implication for delivery claims:** at n=188 paired, a caps effect needs
  roughly ≥7 net discordants in one direction to reach McNemar p<0.05
  (P1 has 3: 5/2). P1's trail>2s effect (net 12, disc 14/2) clears that
  bar pooled but not within seed 29. Any future raw-vs-EMA claim at this
  panel size should pre-register the endpoint (trail>2s vs caps give
  opposite verdicts here) and ≥3 generation seeds, as the night review
  already demanded.

## Confounds blocking causal reading (even where pairs exist)

1. **Sampling-path divergence.** Same generation seed ≠ same sampling
   path once weights differ; paired binary tests absorb this honestly,
   but effect *sizes* from single-seed panels (P3 Kabyle, P5/P6 seed 11)
   cannot be separated from seed luck — the preregistrations say so.
2. **Checkpoint≠weights pairs quoted as delivery effects** (P2; FINDINGS
   S74-16 line; downloads pack's R1 checkpoint).
3. **EMA window grows with step** — every EMA step-curve confounds
   training with averaging length (above). Short continuations forked
   from EMA with a restarted shadow (~57-step effective window at step
   500; parent retention ~1e-18 vs constant-0.999's 0.606 —
   `PREPROCESS_AUDIT.md` P9) mean "EMA" at 500 steps ≈ recent-raw average,
   so raw≈EMA there tests volatility, not parent retention (H3
   reconciliation, binding correction).
4. **Encoder+backbone averaged jointly** — no historical pair separates
   encoder-EMA from backbone-EMA except §14.2's single-checkpoint mixes.
5. **Endpoint choice flips verdicts** (P1: trail>2s yes, caps no;
   dur_ratio proxies are duration ratios, not content completion —
   premature/omission truth needs the recogniser leg, empty on this panel).
6. **Single panel family** (preserve/test8, self-prompt only) for all
   battery pairs; no pause/quiet-coda slices yet.
7. **Missing per-row artifacts** for P3–P7 in this checkout: transcribed
   counts cannot be re-audited for pairing keys, coverage or missingness
   here. `contract_weights` unrecorded in battery JSONs (P1 identity
   rests on specs).

## NOT measured — gaps LAN must fill

1. **Raw twins for every EMA-only battery arm** (pilot C0/C2/D3, C2
   A0/A1): generation-only, same checkpoint/panel/seeds/bundle. Until
   then those receipts say nothing about delivery.
2. **A0-raw / C0-raw volatility probe** on the exact C2/pilot bundles
   (already designed, `LAN_PLAN.md` Stage 1–2; falsifier ≥3pp trail>2s
   or ≥3 caps ⇒ multi-step checkpoints + 2nd training seed everywhere).
   Note the H3 correction: raw≈EMA there does **not** test parent
   retention (P9); only a constant-0.999 fork does.
3. **RAW reads at intermediate steps** (French 100/250/1k/2k; PV 100/250)
   from saved checkpoints — generation-only cost; separates trough shape
   from EMA-window growth.
4. **Paired raw-vs-EMA retention** (PV panel on RAW at 500/2k/4k) — does
   not exist at any step.
5. **Paired raw-vs-EMA phonetic cells on a calibrated panel** with twin
   false alarms + coverage (battery preserve panel's probe cells are
   empty; §14.1 cells are single-gen-seed and worker-local).
6. **§14.2d readout** (N2 RAW @3k/4k) committed with per-row tables, or
   an explicit ABANDONED marker — currently pre-registered, readout not
   findable in repo.
7. **§14.2 mixes / §14.2b α-line / K0X-AVG numeric tables** committed
   (only the §14.3 stop-table summary survives here).
8. **≥3 generation seeds** for any delivery-effect claim at n=188, with
   the primary endpoint pre-registered (trail>2s and caps disagree in P1).
9. **`contract_weights` recorded in readout JSONs** (evaluator summary
   passthrough exists; the battery analyzer reads it but all arms show
   `None` — wire the generation-time value through).
10. **Second training seed for the French degradation curve** (FX3/FX3b
    differ in dose; B1–B3 seed 23 was skipped by adaptive rule).

## MEASURED/descriptive vs causal — strict separation

**Measured (descriptive, within stated scope):** P1's paired differences
above (trail>2s −6.4pp CI excludes 0 pooled, seed-11-concentrated; caps
−1.6pp CI includes 0); §14.1's discordant asymmetries (recomputed p
match publication); French RAW≤EMA ordering at 4k vs equality ≤2k;
seed-noise floors (cap discordance, duration spreads, 127-row seed caps);
non-monotonic step curves as *shapes*.

**Licensed narrowly:** within P1's design (same checkpoint file, panel,
seeds, bundle — only `UPB_GEN_WEIGHTS` flipped), the generations differ
because the delivered weights differ; that is what a delivery contrast
means. The honest estimate is "EMA delivery changed seed-11 trail>2s
outcomes on this panel; seed-29 and caps endpoints show no established
difference at n=188." Nothing stronger.

**Not established (hypotheses / blocked):** that EMA delivery *generally*
improves EOS (P3/P5 disagree by arm and seed; P2 is confounded);
that any step-curve feature (trough, PV500 spike, 4k degradation) is an
EMA-window effect rather than training dynamics (window∝step confound +
sparse RAW grid); that EMA explains C0→A0 (H3 P9: at 500 steps the ramped
EMA is a ~57-step recent average — parent retention untested by any
raw/EMA pair); any retention or phonetic claim for raw-vs-EMA (unmeasured,
above). Correlations between steps, window length, exposure and EOS drift
are exactly the confounded bundle the B3 receipt's correction names;
this inventory adds the delivery-weights axis to that bundle without
claiming to have separated it.

*Files changed by this analysis: this receipt and `analysis_c.py`
(both under `reviews/20261229_ema/`). Read-only
elsewhere. NOT verified: worker-local per-row tables for P3–P7 (not in
checkout); §14.2d execution status; generation-bundle byte identity
beyond recorded revs; any listening/content truth on battery rows.*


===== FILE: reviews/20261229_ema/EMA_ALTERNATIVES_LAN.md =====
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

===== END OF INPUT =====
